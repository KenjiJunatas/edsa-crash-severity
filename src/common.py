"""Shared helpers: configuration, paths, logging, raw-file reading, encoding, metrics."""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import platform
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.environ.get("EDSA_CONFIG", ROOT / "config" / "settings.yaml"))
TEST_LOCK = "TEST_EVALUATED.lock"


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def config_hash() -> str:
    return sha256_file(CONFIG_PATH)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def out_dir(cfg: dict, stage: str) -> Path:
    base = Path(cfg["project"]["outputs"])
    if not base.is_absolute():
        base = ROOT / base
    d = base / stage
    d.mkdir(parents=True, exist_ok=True)
    return d


def outputs_root(cfg: dict) -> Path:
    base = Path(cfg["project"]["outputs"])
    return base if base.is_absolute() else ROOT / base


def get_logger(cfg: dict, stage: str) -> logging.Logger:
    log = logging.getLogger(stage)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.FileHandler(out_dir(cfg, stage) / "log.txt", mode="w", encoding="utf8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(sh)
    log.info("python %s | platform %s | config %s | config sha256 %s",
             platform.python_version(), platform.platform(), CONFIG_PATH, config_hash())
    return log


def write_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)


def read_json(path: Path):
    with open(path, encoding="utf8") as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def raw_archive_path(cfg: dict) -> Path:
    p = Path(cfg["project"]["raw_archive"])
    return p if p.is_absolute() else ROOT / p


def read_raw_tables(cfg: dict) -> dict[str, pd.DataFrame]:
    """Read every tabular file inside the raw archive (or a single raw file) without changing values."""
    path = raw_archive_path(cfg)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw data not found at {path}. Download RTA_EDSA_2007-2016.zip from "
            "https://data.mendeley.com/datasets/hwbf6n4krw/1 and place it there.")
    tables: dict[str, pd.DataFrame] = {}
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                low = name.lower()
                if name.endswith("/") or "__macosx" in low or Path(low).name.startswith("."):
                    continue
                data = z.read(name)
                tables.update(_read_bytes(name, data))
    else:
        tables.update(_read_bytes(path.name, path.read_bytes()))
    if not tables:
        raise ValueError(f"No readable CSV/XLSX/DBF table found in {path}")
    return tables


def _read_bytes(name: str, data: bytes) -> dict[str, pd.DataFrame]:
    """Every table in a file, as text. Spreadsheet sheets are named '<file>::<sheet>'."""
    low = name.lower()
    if low.endswith(".csv") or low.endswith(".txt"):
        for enc in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                return {name: pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, encoding=enc)}
            except UnicodeDecodeError:
                continue
    if low.endswith((".xlsx", ".xls")):
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, dtype=str, keep_default_na=False)
        return {f"{Path(name).name}::{k}": v for k, v in sheets.items()}
    return {}


def norm_text(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().str.replace(r"\s+", " ", regex=True)


def is_missing(s: pd.Series) -> pd.Series:
    t = norm_text(s)
    return t.isin(["", "nan", "none", "null", "n/a", "na", "-", "unknown", "not stated"])


# ---------------- modelling helpers ----------------
INPUT_ORDER = ["hour", "day_of_week", "month", "segment", "collision_type"]


def load_prepared(cfg: dict) -> pd.DataFrame:
    p = out_dir(cfg, "01_prepare") / "prepared.csv"
    df = pd.read_csv(p, dtype={c: str for c in INPUT_ORDER})
    return df


def encoder_and_columns(cfg: dict):
    """OneHotEncoder with fixed category lists and reference (dropped) categories from stage 01."""
    from sklearn.preprocessing import OneHotEncoder
    meta = read_json(out_dir(cfg, "01_prepare") / "categories.json")
    inputs = cfg["inputs"]
    cats = [meta["categories"][c] for c in inputs]
    drop = [meta["reference"][c] for c in inputs]
    enc = OneHotEncoder(categories=cats, drop=drop, handle_unknown="error", sparse_output=False)
    return enc, inputs, meta


def make_pipeline(cfg: dict, model: str, params: dict, seed: int):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    enc, inputs, _ = encoder_and_columns(cfg)
    pre = ColumnTransformer([("onehot", enc, inputs)], remainder="drop", verbose_feature_names_out=False)
    fixed = cfg["fixed_model_settings"]
    if model == "LR":
        f = fixed["logistic_regression"]
        clf = LogisticRegression(C=params["C"], l1_ratio=0.0, solver=f["solver"], max_iter=f["max_iter"],
                                 tol=f["tol"], class_weight="balanced", random_state=seed)
    elif model == "RF":
        f = fixed["random_forest"]
        clf = RandomForestClassifier(n_estimators=params["n_estimators"], max_depth=params["max_depth"],
                                     min_samples_leaf=params["min_samples_leaf"], criterion=f["criterion"],
                                     max_features=f["max_features"], bootstrap=f["bootstrap"],
                                     min_samples_split=f["min_samples_split"], n_jobs=f["n_jobs"],
                                     class_weight="balanced", random_state=seed)
    else:
        raise ValueError(model)
    return Pipeline([("pre", pre), ("clf", clf)])


def candidate_grid(cfg: dict, model: str) -> list[dict]:
    s = cfg["search"]
    if model == "LR":
        return [{"C": c} for c in s["logistic_regression"]["C"]]
    rf = s["random_forest"]
    return [{"n_estimators": n, "max_depth": d, "min_samples_leaf": l}
            for n in rf["n_estimators"] for d in rf["max_depth"] for l in rf["min_samples_leaf"]]


def tie_key(model: str, params: dict):
    """Tie-break order for exactly equal validation means (smaller key wins)."""
    if model == "LR":
        return (params["C"],)
    return (params["max_depth"], -params["min_samples_leaf"], params["n_estimators"])


def binary_metrics(y: np.ndarray, score: np.ndarray, cutoff: float) -> dict:
    from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                                 confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
    pred = (score >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)), "positives": int(y.sum()), "cutoff": float(cutoff),
        "roc_auc": float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else float("nan"),
        "average_precision": float(average_precision_score(y, score)) if y.sum() > 0 else float("nan"),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def refuse_if_test_evaluated(cfg: dict, log: logging.Logger) -> None:
    lock = outputs_root(cfg) / TEST_LOCK
    if lock.exists() and os.environ.get("EDSA_ALLOW_RERUN_AFTER_TEST") != "1":
        log.error("Test set already evaluated (%s). Re-running selection after seeing test results is "
                  "not allowed. Set EDSA_ALLOW_RERUN_AFTER_TEST=1 only for an exact reproduction run "
                  "with an unchanged config.", lock)
        raise SystemExit(2)
