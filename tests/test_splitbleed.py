"""Comprehensive test suite for splitbleed."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from splitbleed import Severity, analyze_file, analyze_source
from splitbleed.cli import main


class TestFitBeforeSplit(unittest.TestCase):
    def test_standard_scaler_fit_transform_before_split(self) -> None:
        code = """
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y)
"""
        findings = analyze_source(code)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule, "fit-before-split")
        self.assertEqual(findings[0].severity, Severity.HIGH)
        self.assertEqual(findings[0].taint_line, 6)
        self.assertEqual(findings[0].line, 7)

    def test_inline_chained_fit_transform_before_split(self) -> None:
        code = """
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

X_vec = TfidfVectorizer().fit_transform(texts)
X_tr, X_te = train_test_split(X_vec)
"""
        findings = analyze_source(code)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule, "fit-before-split")

    def test_fit_only_before_split_still_flagged(self) -> None:
        code = """
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

sc = MinMaxScaler()
sc.fit(X)
X_train, X_test = train_test_split(X)
"""
        findings = analyze_source(code)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule, "fit-before-split")

    def test_import_alias_resolution(self) -> None:
        code = """
from sklearn.preprocessing import RobustScaler as RS
from sklearn.model_selection import train_test_split as tts

X = RS().fit_transform(X)
a, b = tts(X)
"""
        findings = analyze_source(code)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule, "fit-before-split")

    def test_functional_scale_before_split(self) -> None:
        code = """
from sklearn.preprocessing import scale
from sklearn.model_selection import train_test_split

X_s = scale(X)
X_train, X_test = train_test_split(X_s)
"""
        findings = analyze_source(code)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule, "fit-before-split")

    def test_manual_slice_split_after_fit(self) -> None:
        code = """
from sklearn.preprocessing import StandardScaler

X_s = StandardScaler().fit_transform(X)
X_train = X_s[:800]
X_test = X_s[800:]
"""
        findings = analyze_source(code)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule, "fit-before-split")

    def test_pytorch_random_split_after_fit(self) -> None:
        code = """
from sklearn.preprocessing import StandardScaler
from torch.utils.data import random_split

ds = StandardScaler().fit_transform(raw)
train_ds, val_ds = random_split(ds, [80, 20])
"""
        findings = analyze_source(code)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule, "fit-before-split")


class TestFitBeforeCV(unittest.TestCase):
    def test_cross_val_score_on_prescaled_data(self) -> None:
        code = """
from sklearn.decomposition import PCA
from sklearn.model_selection import cross_val_score

X_pca = PCA(n_components=10).fit_transform(X)
scores = cross_val_score(clf, X_pca, y, cv=5)
"""
        findings = analyze_source(code)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule, "fit-before-cv")
        self.assertEqual(findings[0].severity, Severity.HIGH)

    def test_grid_search_cv_fit_on_prescaled_data(self) -> None:
        code = """
from sklearn.feature_selection import SelectKBest
from sklearn.model_selection import GridSearchCV

X_sel = SelectKBest(k=20).fit_transform(X, y)
gs = GridSearchCV(clf, {"C": [1, 10]})
gs.fit(X_sel, y)
"""
        findings = analyze_source(code)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule, "fit-before-cv")

    def test_kfold_split_on_prescaled_data(self) -> None:
        code = """
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold

X_imp = SimpleImputer().fit_transform(X)
skf = StratifiedKFold(n_splits=5)
for tr, va in skf.split(X_imp, y):
    pass
"""
        findings = analyze_source(code)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule, "fit-before-cv")

    def test_pipeline_inside_cv_is_clean(self) -> None:
        code = """
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression())])
scores = cross_val_score(pipe, X, y, cv=5)
"""
        findings = analyze_source(code)
        self.assertEqual(findings, [])


class TestResampleBeforeSplit(unittest.TestCase):
    def test_smote_before_train_test_split(self) -> None:
        code = """
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split

X_res, y_res = SMOTE().fit_resample(X, y)
X_tr, X_te, y_tr, y_te = train_test_split(X_res, y_res)
"""
        findings = analyze_source(code)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule, "resample-before-split")
        self.assertEqual(findings[0].severity, Severity.HIGH)

    def test_smote_after_split_on_train_only_is_clean(self) -> None:
        code = """
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split

X_tr, X_te, y_tr, y_te = train_test_split(X, y)
X_tr_res, y_tr_res = SMOTE().fit_resample(X_tr, y_tr)
"""
        findings = analyze_source(code)
        self.assertEqual(findings, [])


class TestGlobalAggBeforeSplit(unittest.TestCase):
    def test_fillna_mean_before_split_with_lineage(self) -> None:
        code = """
from sklearn.model_selection import train_test_split

df["age"] = df["age"].fillna(df["age"].mean())
X = df.drop(columns=["target"])
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y)
"""
        findings = analyze_source(code)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule, "global-agg-before-split")
        self.assertEqual(findings[0].severity, Severity.MEDIUM)

    def test_stored_numpy_mean_std_normalization_before_split(self) -> None:
        code = """
import numpy as np
from sklearn.model_selection import train_test_split

mu = np.mean(X)
sd = np.std(X)
X_norm = (X - mu) / sd
X_train, X_test = train_test_split(X_norm)
"""
        findings = analyze_source(code)
        rules = [f.rule for f in findings]
        self.assertIn("global-agg-before-split", rules)

    def test_exploratory_print_mean_is_clean(self) -> None:
        code = """
from sklearn.model_selection import train_test_split

print(df["age"].mean())
X_train, X_test = train_test_split(df)
"""
        findings = analyze_source(code)
        self.assertEqual(findings, [])

    def test_row_wise_mean_axis_1_is_clean(self) -> None:
        code = """
from sklearn.model_selection import train_test_split

df["row_avg"] = df.mean(axis=1)
X_train, X_test = train_test_split(df)
"""
        findings = analyze_source(code)
        self.assertEqual(findings, [])


class TestFitOnTest(unittest.TestCase):
    def test_refit_same_scaler_on_test(self) -> None:
        code = """
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

X_train, X_test = train_test_split(X)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.fit_transform(X_test)
"""
        findings = analyze_source(code)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule, "fit-on-test")
        self.assertIn("Refitting", findings[0].message)
        self.assertEqual(findings[0].taint_line, 7)

    def test_fresh_scaler_fit_on_test_param(self) -> None:
        code = """
from sklearn.preprocessing import MinMaxScaler

def normalize(X_train, X_val):
    X_train = MinMaxScaler().fit_transform(X_train)
    X_val = MinMaxScaler().fit_transform(X_val)
    return X_train, X_val
"""
        findings = analyze_source(code)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule, "fit-on-test")

    def test_kfold_loop_fit_on_val_index(self) -> None:
        code = """
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

kf = KFold(n_splits=5)
for tr_idx, va_idx in kf.split(X):
    sc = StandardScaler()
    X_tr = sc.fit_transform(X[tr_idx])
    X_va = sc.fit_transform(X[va_idx])
"""
        findings = analyze_source(code)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule, "fit-on-test")

    def test_correct_fit_train_transform_test_is_clean(self) -> None:
        code = """
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

X_train, X_test = train_test_split(X)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
"""
        findings = analyze_source(code)
        self.assertEqual(findings, [])


class TestFalsePositiveSuppressionAndScopes(unittest.TestCase):
    def test_stateless_normalizer_is_clean(self) -> None:
        code = """
from sklearn.preprocessing import Normalizer
from sklearn.model_selection import train_test_split

X_n = Normalizer().fit_transform(X)
X_train, X_test = train_test_split(X_n)
"""
        findings = analyze_source(code)
        self.assertEqual(findings, [])

    def test_separate_functions_do_not_bleed_scope(self) -> None:
        code = """
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def train_prod(X):
    return StandardScaler().fit_transform(X)

def eval_model(X, y):
    return train_test_split(X, y)
"""
        findings = analyze_source(code)
        self.assertEqual(findings, [])

    def test_inline_ignore_pragma(self) -> None:
        code = """
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

X_s = StandardScaler().fit_transform(X)  # splitbleed: ignore[fit-before-split]
X_train, X_test = train_test_split(X_s)
"""
        findings = analyze_source(code)
        self.assertEqual(findings, [])


class TestNotebookAndCLI(unittest.TestCase):
    def test_ipynb_with_magics_and_cell_mapping(self) -> None:
        nb = {
            "cells": [
                {"cell_type": "markdown", "source": ["# Experiment"]},
                {
                    "cell_type": "code",
                    "source": [
                        "%matplotlib inline\n",
                        "from sklearn.preprocessing import StandardScaler\n",
                        "from sklearn.model_selection import train_test_split\n",
                    ],
                },
                {
                    "cell_type": "code",
                    "source": [
                        "X_s = StandardScaler().fit_transform(X)\n",
                        "X_tr, X_te = train_test_split(X_s)\n",
                    ],
                },
            ],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        with tempfile.TemporaryDirectory() as tmp:
            nb_path = Path(tmp) / "exp.ipynb"
            nb_path.write_text(json.dumps(nb), encoding="utf-8")
            findings = analyze_file(nb_path)
            self.assertEqual(len(findings), 1)
            self.assertEqual(findings[0].rule, "fit-before-split")
            self.assertEqual(findings[0].cell_index, 2)
            self.assertEqual(findings[0].cell_line, 2)
            self.assertIn("cell 2, line 2", findings[0].location())

    def test_cli_json_and_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.py"
            bad.write_text(
                "from sklearn.preprocessing import StandardScaler\n"
                "from sklearn.model_selection import train_test_split\n"
                "X = StandardScaler().fit_transform(X)\n"
                "a, b = train_test_split(X)\n",
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main([str(bad), "--format", "json", "--fail-on", "high"])
            self.assertEqual(rc, 1)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["scanned_files"], 1)
            self.assertEqual(len(data["findings"]), 1)
            self.assertEqual(data["findings"][0]["rule"], "fit-before-split")

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = main([str(bad), "--ignore", "fit-before-split", "--fail-on", "high"])
            self.assertEqual(rc2, 0)

    def test_cli_markdown_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clean = Path(tmp) / "clean.py"
            clean.write_text("x = 1\n", encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main([str(clean), "--format", "markdown"])
            self.assertEqual(rc, 0)
            self.assertIn("No split-leakage findings", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
