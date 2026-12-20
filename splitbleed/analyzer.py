"""AST-based static data-flow analyzer for ML train/test split leakage."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable

from .catalog import (
    AGG_FUNCTIONS,
    AGG_METHODS,
    CV_EVAL_FUNCTIONS,
    CV_SEARCH_CLASSES,
    CV_SPLITTER_CLASSES,
    DIRECT_SPLIT_FUNCTIONS,
    FIT_METHODS,
    FUNCTIONAL_FIT_HELPERS,
    RESAMPLE_METHODS,
    RESAMPLERS,
    STATEFUL_TRANSFORMERS,
    STATELESS_TRANSFORMERS,
)
from .notebook import LineOrigin, extract_notebook_source


class Severity(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"

    @property
    def rank(self) -> int:
        return {"low": 1, "medium": 2, "high": 3}[self.value]


@dataclass(frozen=True)
class Finding:
    rule: str
    severity: Severity
    file: str
    line: int
    message: str
    taint_line: int | None = None
    cell_index: int | None = None
    cell_line: int | None = None
    suggestion: str = ""

    def location(self) -> str:
        if self.cell_index is not None and self.cell_line is not None:
            return f"{self.file} (cell {self.cell_index}, line {self.cell_line})"
        return f"{self.file}:{self.line}"

    def to_dict(self) -> dict[str, object]:
        d: dict[str, object] = {
            "rule": self.rule,
            "severity": self.severity.value,
            "file": self.file,
            "line": self.line,
            "message": self.message,
        }
        if self.taint_line is not None:
            d["taint_line"] = self.taint_line
        if self.cell_index is not None:
            d["cell_index"] = self.cell_index
            d["cell_line"] = self.cell_line
        if self.suggestion:
            d["suggestion"] = self.suggestion
        return d


@dataclass(frozen=True)
class Taint:
    kind: str       # "fit", "resample", "agg"
    line: int
    detail: str     # e.g. "StandardScaler.fit_transform", "SMOTE.fit_resample", "df.mean()"


@dataclass
class TransformerInfo:
    kind: str       # "stateful", "resampler", "stateless", "cv_splitter", "cv_search"
    class_name: str
    fitted_on_train_line: int | None = None
    fitted_on_datasets: list[tuple[str, int]] = field(default_factory=list)


_TEST_NAME_RE = re.compile(
    r"(?:^|_)(?:test|val|valid|validation|eval|holdout)(?:$|_|\d)",
    re.IGNORECASE,
)
_TRAIN_NAME_RE = re.compile(
    r"(?:^|_)(?:train|trn|fit)(?:$|_|\d)",
    re.IGNORECASE,
)
_IGNORE_RE = re.compile(r"#\s*splitbleed:\s*ignore(?:\[([^\]]+)\])?", re.IGNORECASE)


def _parse_inline_ignores(source: str) -> dict[int, set[str] | None]:
    """Map 1-based line number -> set of ignored rules (None means ignore all rules)."""
    ignores: dict[int, set[str] | None] = {}
    for lineno, line in enumerate(source.splitlines(), start=1):
        m = _IGNORE_RE.search(line)
        if m:
            rules_raw = m.group(1)
            if rules_raw:
                ignores[lineno] = {r.strip().lower() for r in rules_raw.split(",") if r.strip()}
            else:
                ignores[lineno] = None
    return ignores


def _is_ignored(ignores: dict[int, set[str] | None], line: int, rule: str, taint_line: int | None = None) -> bool:
    for ln in (line, taint_line):
        if ln is not None and ln in ignores:
            rules = ignores[ln]
            if rules is None or rule.lower() in rules:
                return True
    return False


def _root_name(node: ast.AST) -> str | None:
    """Return the root variable name for Name, Subscript (df['a']), or Attribute (df.values)."""
    cur = node
    while True:
        if isinstance(cur, ast.Name):
            return cur.id
        if isinstance(cur, ast.Subscript):
            cur = cur.value
            continue
        if isinstance(cur, ast.Attribute):
            cur = cur.value
            continue
        return None


def _all_referenced_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
            names.add(child.id)
    return names


def _unpack_targets(target: ast.AST) -> list[str | None]:
    """Return flat list of target variable names for an assignment target."""
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        out: list[str | None] = []
        for elt in target.elts:
            if isinstance(elt, ast.Name):
                out.append(elt.id)
            elif isinstance(elt, ast.Starred) and isinstance(elt.value, ast.Name):
                out.append(elt.value.id)
            else:
                out.append(None)
        return out
    if isinstance(target, ast.Subscript):
        rn = _root_name(target)
        return [rn] if rn else []
    return []


def _call_name(func: ast.AST, aliases: dict[str, str]) -> str | None:
    """Resolve a Call's function/constructor name through import aliases."""
    if isinstance(func, ast.Name):
        return aliases.get(func.id, func.id)
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


class _ScopeAnalyzer:
    """Analyzes one lexical scope (module body or function body) sequentially."""

    def __init__(
        self,
        file_path: str,
        aliases: dict[str, str],
        ignores: dict[int, set[str] | None],
        line_map: dict[int, LineOrigin] | None = None,
        initial_test_vars: set[str] | None = None,
        initial_train_vars: set[str] | None = None,
    ) -> None:
        self.file_path = file_path
        self.aliases = aliases
        self.ignores = ignores
        self.line_map = line_map or {}

        self.instances: dict[str, TransformerInfo] = {}
        self.taints: dict[str, list[Taint]] = {}
        self.lineage: dict[str, set[str]] = {}
        self.agg_vars: dict[str, tuple[str, str, int]] = {}
        self.test_vars: set[str] = set(initial_test_vars or ())
        self.train_vars: set[str] = set(initial_train_vars or ())
        self.test_index_vars: set[str] = set()
        self.train_index_vars: set[str] = set()
        self.slice_splits: dict[str, list[tuple[bool, str, int]]] = {}
        self._seen: set[tuple[str, int, int | None]] = set()
        self.findings: list[Finding] = []

    def _emit(
        self,
        rule: str,
        severity: Severity,
        line: int,
        message: str,
        taint_line: int | None = None,
        suggestion: str = "",
    ) -> None:
        if _is_ignored(self.ignores, line, rule, taint_line):
            return
        key = (rule, line, taint_line)
        if key in self._seen:
            return
        self._seen.add(key)
        origin = self.line_map.get(line)
        self.findings.append(
            Finding(
                rule=rule,
                severity=severity,
                file=self.file_path,
                line=line,
                message=message,
                taint_line=taint_line,
                cell_index=origin.cell_index if origin else None,
                cell_line=origin.cell_line if origin else None,
                suggestion=suggestion,
            )
        )

    def _add_taint(self, var: str, taint: Taint) -> None:
        existing = self.taints.setdefault(var, [])
        if not any(t.kind == taint.kind and t.line == taint.line for t in existing):
            existing.append(taint)

    def _get_taints(self, var: str) -> list[Taint]:
        """Collect direct and ancestor taints for a dataset variable."""
        result: list[Taint] = []
        visited: set[str] = set()
        stack = [var]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            result.extend(self.taints.get(cur, ()))
            for parent in self.lineage.get(cur, ()):
                if parent not in visited:
                    stack.append(parent)
        return result

    def _is_test_expr(self, node: ast.AST) -> tuple[bool, str]:
        """Check whether an expression refers to a test/validation split."""
        if isinstance(node, ast.Subscript):
            slice_names = _all_referenced_names(node.slice)
            if slice_names & self.test_index_vars:
                idx = next(iter(slice_names & self.test_index_vars))
                rn = _root_name(node.value) or "data"
                return True, f"{rn}[{idx}]"
            rn = _root_name(node)
            if rn and self._is_test_var(rn):
                return True, rn
        rn = _root_name(node)
        if rn and self._is_test_var(rn):
            return True, rn
        return False, ""

    def _is_test_var(self, name: str) -> bool:
        if name in self.train_vars:
            return False
        if name in self.test_vars:
            return True
        return bool(_TEST_NAME_RE.search(name)) and not bool(_TRAIN_NAME_RE.search(name))

    def _is_train_expr(self, node: ast.AST) -> bool:
        if isinstance(node, ast.Subscript):
            slice_names = _all_referenced_names(node.slice)
            if slice_names & self.train_index_vars:
                return True
        rn = _root_name(node)
        if not rn:
            return False
        if rn in self.train_vars:
            return True
        return bool(_TRAIN_NAME_RE.search(rn)) and not bool(_TEST_NAME_RE.search(rn))

    def _classify_constructor(self, call: ast.Call) -> TransformerInfo | None:
        cname = _call_name(call.func, self.aliases)
        if not cname:
            return None
        if cname in STATELESS_TRANSFORMERS:
            return TransformerInfo(kind="stateless", class_name=cname)
        if cname in RESAMPLERS:
            return TransformerInfo(kind="resampler", class_name=cname)
        if cname in STATEFUL_TRANSFORMERS:
            return TransformerInfo(kind="stateful", class_name=cname)
        if cname in CV_SPLITTER_CLASSES:
            return TransformerInfo(kind="cv_splitter", class_name=cname)
        if cname in CV_SEARCH_CLASSES:
            return TransformerInfo(kind="cv_search", class_name=cname)
        return None

    def _resolve_receiver_info(self, recv: ast.AST) -> tuple[TransformerInfo | None, str | None]:
        """Return (TransformerInfo, instance_var_name_or_None) for a method call receiver."""
        if isinstance(recv, ast.Name):
            return self.instances.get(recv.id), recv.id
        if isinstance(recv, ast.Call):
            return self._classify_constructor(recv), None
        return None, None

    def _find_agg_in_expr(self, node: ast.AST) -> list[tuple[str, str, int]]:
        """Find whole-dataset aggregation calls or previously stored agg vars inside an expression."""
        hits: list[tuple[str, str, int]] = []
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                is_mod_agg = (
                    isinstance(child.func, ast.Attribute)
                    and _root_name(child.func.value) in ("np", "numpy", "pd", "pandas", "math", "statistics")
                )
                if isinstance(child.func, ast.Attribute) and child.func.attr in AGG_METHODS and not is_mod_agg:
                    if self._has_axis_one(child):
                        continue
                    rn = _root_name(child.func.value)
                    if rn:
                        hits.append((rn, f"{rn}.{child.func.attr}()", child.lineno))
                else:
                    fn = _call_name(child.func, self.aliases)
                    if fn in AGG_FUNCTIONS and child.args:
                        if self._has_axis_one(child):
                            continue
                        rn = _root_name(child.args[0])
                        if rn:
                            hits.append((rn, f"{fn}({rn})", child.lineno))
            elif isinstance(child, ast.Name) and child.id in self.agg_vars:
                hits.append(self.agg_vars[child.id])
        return hits

    @staticmethod
    def _has_axis_one(call: ast.Call) -> bool:
        for kw in call.keywords:
            if kw.arg == "axis" and isinstance(kw.value, ast.Constant) and kw.value.value in (1, "columns"):
                return True
        return False

    def _check_split_inputs(self, arg_nodes: Iterable[ast.AST], split_line: int, split_kind: str, split_name: str) -> None:
        """Check whether any dataset passed to a split/CV call carries pre-split taint."""
        for arg in arg_nodes:
            names = _all_referenced_names(arg)
            rn = _root_name(arg)
            if rn:
                names.add(rn)
            for name in sorted(names):
                taints = self._get_taints(name)
                for t in taints:
                    if t.line > split_line:
                        continue
                    if t.kind == "resample":
                        self._emit(
                            rule="resample-before-split",
                            severity=Severity.HIGH,
                            line=split_line,
                            taint_line=t.line,
                            message=(
                                f"Dataset '{name}' was resampled via {t.detail} on line {t.line} "
                                f"before {split_name}() on line {split_line}; synthetic/duplicated samples "
                                f"leak across train and validation/test splits."
                            ),
                            suggestion="Split into train/test first, or wrap the resampler inside an imblearn Pipeline during cross-validation.",
                        )
                    elif t.kind == "fit":
                        rule = "fit-before-cv" if split_kind == "cv" else "fit-before-split"
                        suggestion = (
                            "Wrap the transformer and estimator in sklearn.pipeline.Pipeline before passing raw data to cross-validation."
                            if split_kind == "cv"
                            else "Call train_test_split() first, then .fit_transform() on X_train and .transform() on X_test."
                        )
                        self._emit(
                            rule=rule,
                            severity=Severity.HIGH,
                            line=split_line,
                            taint_line=t.line,
                            message=(
                                f"Dataset '{name}' was fitted/transformed with {t.detail} on line {t.line} "
                                f"before {split_name}() on line {split_line}, leaking test/fold statistics into training."
                            ),
                            suggestion=suggestion,
                        )
                    elif t.kind == "agg":
                        self._emit(
                            rule="global-agg-before-split",
                            severity=Severity.MEDIUM,
                            line=split_line,
                            taint_line=t.line,
                            message=(
                                f"Dataset '{name}' uses whole-dataset statistic {t.detail} (line {t.line}) "
                                f"before {split_name}() on line {split_line}, leaking test-set distribution info."
                            ),
                            suggestion="Compute imputation/scaling statistics only on the training split and apply them to test/validation.",
                        )

    def _handle_fit_call(self, call: ast.Call, assigned_targets: list[str | None]) -> bool:
        """Handle .fit() / .fit_transform() / .fit_resample() or functional preprocessing helpers."""
        if not isinstance(call.func, ast.Attribute) or (
            isinstance(call.func.value, ast.Name)
            and call.func.value.id in ("pd", "pandas", "preprocessing", "skprep")
        ):
            fn = _call_name(call.func, self.aliases)
            if fn in FUNCTIONAL_FIT_HELPERS and call.args:
                arg0 = call.args[0]
                is_test, test_label = self._is_test_expr(arg0)
                if is_test:
                    self._emit(
                        rule="fit-on-test",
                        severity=Severity.HIGH,
                        line=call.lineno,
                        message=f"Applying dataset-level preprocessing helper '{fn}()' directly on test/val split '{test_label}'.",
                        suggestion="Fit a stateful transformer on the training split and call .transform() on test/val.",
                    )
                else:
                    src = _root_name(arg0)
                    taint = Taint(kind="fit", line=call.lineno, detail=f"{fn}()")
                    for tgt in assigned_targets:
                        if tgt:
                            self._add_taint(tgt, taint)
                            if src and src != tgt:
                                self.lineage.setdefault(tgt, set()).add(src)
                    if src and not assigned_targets:
                        self._add_taint(src, taint)
                return True

        if not isinstance(call.func, ast.Attribute):
            return False

        method = call.func.attr
        if method not in FIT_METHODS and method not in RESAMPLE_METHODS:
            return False

        info, recv_var = self._resolve_receiver_info(call.func.value)
        if info and info.kind == "stateless":
            return True

        if info and info.kind == "cv_search":
            if call.args:
                self._check_split_inputs([call.args[0]], call.lineno, "cv", f"{info.class_name}.fit")
            return True

        if not call.args:
            return False
        arg0 = call.args[0]

        is_resampler = (method in RESAMPLE_METHODS) or (info is not None and info.kind == "resampler")
        is_stateful = (info is not None and info.kind == "stateful") or (method in ("fit_transform", "fit_on_texts", "adapt"))

        is_test, test_label = self._is_test_expr(arg0)
        if is_test and (is_resampler or is_stateful or (info is not None and info.fitted_on_train_line is not None)):
            if info and info.fitted_on_train_line is not None:
                desc = f"'{recv_var}' ({info.class_name})" if recv_var else info.class_name
                self._emit(
                    rule="fit-on-test",
                    severity=Severity.HIGH,
                    line=call.lineno,
                    taint_line=info.fitted_on_train_line,
                    message=(
                        f"Refitting {desc} via .{method}() on test/val split '{test_label}' "
                        f"(already fitted on training data on line {info.fitted_on_train_line})."
                    ),
                    suggestion=f"Use {recv_var or 'transformer'}.transform({test_label}) instead of .{method}().",
                )
            else:
                cname = info.class_name if info else (recv_var or "transformer")
                self._emit(
                    rule="fit-on-test",
                    severity=Severity.HIGH,
                    line=call.lineno,
                    message=f"Calling {cname}.{method}() on test/val split '{test_label}' leaks test statistics or mutates test distribution.",
                    suggestion="Fit transformers/resamplers strictly on the training split and apply .transform() to test/val.",
                )
            return True

        if self._is_train_expr(arg0):
            if info is not None:
                info.fitted_on_train_line = call.lineno
            elif recv_var and method in ("fit", "fit_transform"):
                self.instances[recv_var] = TransformerInfo(
                    kind="stateful",
                    class_name=recv_var,
                    fitted_on_train_line=call.lineno,
                )
            return True

        if is_resampler or is_stateful:
            src = _root_name(arg0)
            cname = info.class_name if info else (recv_var or "transformer")
            taint = Taint(
                kind="resample" if is_resampler else "fit",
                line=call.lineno,
                detail=f"{cname}.{method}",
            )
            if src:
                self._add_taint(src, taint)
                if info is not None:
                    info.fitted_on_datasets.append((src, call.lineno))
            for tgt in assigned_targets:
                if tgt:
                    self._add_taint(tgt, taint)
                    if src and src != tgt:
                        self.lineage.setdefault(tgt, set()).add(src)
            return True

        return False

    def _handle_split_call(self, call: ast.Call, assigned_targets: list[str | None]) -> bool:
        """Handle train_test_split, random_split, CV functions, and splitter.split()."""
        fn = _call_name(call.func, self.aliases)

        if fn in DIRECT_SPLIT_FUNCTIONS:
            data_args = call.args[:1] if fn == "random_split" else list(call.args)
            self._check_split_inputs(data_args, call.lineno, "split", fn)
            if fn == "train_test_split" and len(assigned_targets) >= 2 and len(assigned_targets) % 2 == 0:
                for idx, tgt in enumerate(assigned_targets):
                    if not tgt:
                        continue
                    if idx % 2 == 0:
                        self.train_vars.add(tgt)
                    else:
                        self.test_vars.add(tgt)
            elif fn == "random_split" and len(assigned_targets) >= 2:
                if assigned_targets[0]:
                    self.train_vars.add(assigned_targets[0])
                for tgt in assigned_targets[1:]:
                    if tgt:
                        self.test_vars.add(tgt)
            return True

        if fn in CV_EVAL_FUNCTIONS:
            if len(call.args) >= 2:
                self._check_split_inputs([call.args[1]], call.lineno, "cv", fn)
            for kw in call.keywords:
                if kw.arg == "X":
                    self._check_split_inputs([kw.value], call.lineno, "cv", fn)
            return True

        if isinstance(call.func, ast.Attribute) and call.func.attr == "split":
            info, _ = self._resolve_receiver_info(call.func.value)
            if info and info.kind == "cv_splitter":
                if call.args:
                    self._check_split_inputs([call.args[0]], call.lineno, "cv", f"{info.class_name}.split")
                return True

        return False

    def _check_slice_split(self, target_var: str, value: ast.AST, line: int) -> None:
        """Detect manual slice splits like X_train = X[:n]; X_test = X[n:]."""
        if not isinstance(value, ast.Subscript):
            return
        sl = value.slice
        if not isinstance(sl, ast.Slice):
            return
        base = value.value
        if isinstance(base, ast.Attribute) and base.attr in ("iloc", "loc"):
            base = base.value
        ds = _root_name(base)
        if not ds:
            return
        is_upper = sl.lower is None and sl.upper is not None
        is_lower = sl.lower is not None and sl.upper is None
        if not (is_upper or is_lower):
            return

        entries = self.slice_splits.setdefault(ds, [])
        entries.append((is_upper, target_var, line))
        has_upper = any(e[0] for e in entries)
        has_lower = any(not e[0] for e in entries)
        if has_upper and has_lower:
            self._check_split_inputs([ast.Name(id=ds, ctx=ast.Load())], line, "split", "slice split")
            for upper_flag, var_name, _ in entries:
                if upper_flag and not _TEST_NAME_RE.search(var_name):
                    self.train_vars.add(var_name)
                elif not upper_flag and not _TRAIN_NAME_RE.search(var_name):
                    self.test_vars.add(var_name)

    def _process_assignment(self, targets: list[ast.AST], value: ast.AST, line: int) -> None:
        flat_targets: list[str | None] = []
        for t in targets:
            flat_targets.extend(_unpack_targets(t))

        if isinstance(value, ast.Call):
            ctor = self._classify_constructor(value)
            if ctor is not None and len(flat_targets) == 1 and flat_targets[0]:
                self.instances[flat_targets[0]] = ctor
                return

            if self._handle_split_call(value, flat_targets):
                return

            if self._handle_fit_call(value, flat_targets):
                return

            is_direct_agg = False
            is_mod_agg = (
                isinstance(value.func, ast.Attribute)
                and _root_name(value.func.value) in ("np", "numpy", "pd", "pandas", "math", "statistics")
            )
            if isinstance(value.func, ast.Attribute) and value.func.attr in AGG_METHODS and not is_mod_agg and not self._has_axis_one(value):
                rn = _root_name(value.func.value)
                if rn:
                    is_direct_agg = True
                    if len(flat_targets) == 1 and flat_targets[0]:
                        self.agg_vars[flat_targets[0]] = (rn, f"{rn}.{value.func.attr}()", line)
            else:
                fn = _call_name(value.func, self.aliases)
                if fn in AGG_FUNCTIONS and value.args and not self._has_axis_one(value):
                    rn = _root_name(value.args[0])
                    if rn:
                        is_direct_agg = True
                        if len(flat_targets) == 1 and flat_targets[0]:
                            self.agg_vars[flat_targets[0]] = (rn, f"{fn}({rn})", line)
            if is_direct_agg:
                return

        ref_names = _all_referenced_names(value)
        for tgt in flat_targets:
            if not tgt:
                continue
            for r in ref_names:
                if r != tgt:
                    self.lineage.setdefault(tgt, set()).add(r)
            if isinstance(value, ast.Subscript):
                slice_names = _all_referenced_names(value.slice)
                if slice_names & self.test_index_vars:
                    self.test_vars.add(tgt)
                elif slice_names & self.train_index_vars:
                    self.train_vars.add(tgt)
            self._check_slice_split(tgt, value, line)

        agg_hits = self._find_agg_in_expr(value)
        if agg_hits:
            for tgt in flat_targets:
                if not tgt or self._is_train_expr(ast.Name(id=tgt, ctx=ast.Load())):
                    continue
                for ds_name, agg_desc, agg_line in agg_hits:
                    if self._is_train_expr(ast.Name(id=ds_name, ctx=ast.Load())):
                        continue
                    taint = Taint(kind="agg", line=agg_line, detail=agg_desc)
                    self._add_taint(tgt, taint)

    def visit_stmts(self, stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            self.visit_stmt(stmt)

    def visit_stmt(self, stmt: ast.stmt) -> None:
        if isinstance(stmt, ast.Assign):
            self._process_assignment(stmt.targets, stmt.value, stmt.lineno)
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            self._process_assignment([stmt.target], stmt.value, stmt.lineno)
        elif isinstance(stmt, ast.AugAssign):
            self._process_assignment([stmt.target], stmt.value, stmt.lineno)
        elif isinstance(stmt, (ast.Expr, ast.Return)) and isinstance(stmt.value, ast.Call):
            if not self._handle_split_call(stmt.value, []):
                self._handle_fit_call(stmt.value, [])
        elif isinstance(stmt, ast.For):
            # Handle: for train_idx, test_idx in kf.split(X, y):
            if isinstance(stmt.iter, ast.Call):
                if self._handle_split_call(stmt.iter, []):
                    loop_targets = _unpack_targets(stmt.target)
                    if len(loop_targets) == 2:
                        if loop_targets[0]:
                            self.train_index_vars.add(loop_targets[0])
                        if loop_targets[1]:
                            self.test_index_vars.add(loop_targets[1])
            self.visit_stmts(stmt.body)
            self.visit_stmts(stmt.orelse)
        elif isinstance(stmt, (ast.If, ast.While, ast.With)):
            self.visit_stmts(stmt.body)
            if isinstance(stmt, (ast.If, ast.While)):
                self.visit_stmts(stmt.orelse)
        elif isinstance(stmt, ast.Try):
            self.visit_stmts(stmt.body)
            for h in stmt.handlers:
                self.visit_stmts(h.body)
            self.visit_stmts(stmt.orelse)
            self.visit_stmts(stmt.finalbody)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            init_test: set[str] = set()
            init_train: set[str] = set()
            for arg in stmt.args.args + stmt.args.kwonlyargs:
                if _TEST_NAME_RE.search(arg.arg) and not _TRAIN_NAME_RE.search(arg.arg):
                    init_test.add(arg.arg)
                elif _TRAIN_NAME_RE.search(arg.arg) and not _TEST_NAME_RE.search(arg.arg):
                    init_train.add(arg.arg)
            child = _ScopeAnalyzer(
                file_path=self.file_path,
                aliases=self.aliases,
                ignores=self.ignores,
                line_map=self.line_map,
                initial_test_vars=init_test,
                initial_train_vars=init_train,
            )
            child.visit_stmts(stmt.body)
            self.findings.extend(child.findings)
        elif isinstance(stmt, ast.ClassDef):
            self.visit_stmts(stmt.body)


def _collect_import_aliases(tree: ast.AST) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.asname:
                    aliases[alias.asname] = alias.name
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    aliases[alias.asname] = alias.name
    return aliases


def analyze_source(
    source: str,
    file_path: str = "<string>",
    line_map: dict[int, LineOrigin] | None = None,
) -> list[Finding]:
    """Analyze Python source code and return detected split-leakage findings."""
    tree = ast.parse(source, filename=file_path)
    aliases = _collect_import_aliases(tree)
    ignores = _parse_inline_ignores(source)
    analyzer = _ScopeAnalyzer(
        file_path=file_path,
        aliases=aliases,
        ignores=ignores,
        line_map=line_map,
    )
    analyzer.visit_stmts(tree.body)
    analyzer.findings.sort(key=lambda f: (f.line, -f.severity.rank, f.rule))
    return analyzer.findings


def analyze_file(path: str | Path) -> list[Finding]:
    """Analyze a .py or .ipynb file."""
    p = Path(path)
    if p.suffix == ".ipynb":
        nb = extract_notebook_source(p)
        return analyze_source(nb.source, file_path=str(p), line_map=nb.line_map)
    source = p.read_text(encoding="utf-8")
    return analyze_source(source, file_path=str(p))
