"""Jupyter notebook (.ipynb) code extraction with cell/line mapping."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LineOrigin:
    cell_index: int  # 1-based code cell index
    cell_line: int   # 1-based line within that cell


@dataclass(frozen=True)
class ExtractedNotebook:
    source: str
    line_map: dict[int, LineOrigin]  # 1-based virtual line -> LineOrigin


def _sanitize_notebook_line(line: str) -> str:
    """Replace IPython line/cell magics and shell escapes with comments, preserving line count."""
    stripped = line.lstrip()
    if stripped.startswith(("%%", "%", "!")):
        indent = line[: len(line) - len(stripped)]
        return f"{indent}# [ipython-magic] {stripped}"
    return line


def extract_notebook_source(path: Path) -> ExtractedNotebook:
    """Parse a .ipynb file and concatenate its Python code cells with line mapping."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    cells = raw.get("cells", [])
    out_lines: list[str] = []
    line_map: dict[int, LineOrigin] = {}
    virtual_line = 0
    code_cell_num = 0

    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        code_cell_num += 1
        src = cell.get("source", [])
        if isinstance(src, str):
            cell_lines = src.splitlines()
        else:
            cell_lines = "".join(src).splitlines()

        first_non_empty = next((ln.strip() for ln in cell_lines if ln.strip()), "")
        if first_non_empty.startswith("%%") and not first_non_empty.startswith("%%time"):
            for idx, ln in enumerate(cell_lines, start=1):
                virtual_line += 1
                out_lines.append(f"# [cell-magic] {ln}")
                line_map[virtual_line] = LineOrigin(cell_index=code_cell_num, cell_line=idx)
            continue

        for idx, ln in enumerate(cell_lines, start=1):
            virtual_line += 1
            out_lines.append(_sanitize_notebook_line(ln))
            line_map[virtual_line] = LineOrigin(cell_index=code_cell_num, cell_line=idx)

    return ExtractedNotebook(source="\n".join(out_lines) + ("\n" if out_lines else ""), line_map=line_map)
