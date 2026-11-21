"""Automated checks of the pipeline rules, run on a SYNTHETIC fixture (never on reported results).

    .venv/bin/python -m pytest -q tests
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
STAGES = ["00_inspect", "01_prepare", "02_validate", "03_learning_curves", "04_final_test",
          "05_bootstrap", "06_shap", "07_dashboard_assets"]


def run(stage, cfg_path, extra_env=None, check=True):
    env = dict(os.environ, EDSA_CONFIG=str(cfg_path), **(extra_env or {}))
    return subprocess.run([PY, f"stage_{stage}.py"], cwd=ROOT / "src", env=env, capture_output=True,
                          text=True, check=check)


def make_cfg(tmp: Path, out_name: str) -> Path:
    cfg = yaml.safe_load(open(ROOT / "tests" / "fixture_settings.yaml"))
    cfg["project"]["raw_archive"] = str(tmp / "synthetic.zip")
    cfg["project"]["outputs"] = str(tmp / out_name)
    p = tmp / f"{out_name}.yaml"
    yaml.safe_dump(cfg, open(p, "w"), sort_keys=False)
    return p


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("edsa")
    subprocess.run([PY, str(ROOT / "tests" / "make_fixture.py"), str(tmp / "synthetic.zip")], check=True)
    cfg = make_cfg(tmp, "run1")
    for s in STAGES:
        r = run(s, cfg, check=False)
        assert r.returncode == 0, f"stage {s} failed:\n{r.stdout}\n{r.stderr}"
    return tmp, cfg


def test_main_cause_and_outcome_columns_not_inputs(pipeline):
    tmp, cfg = pipeline
    c = yaml.safe_load(open(cfg))
    assert c["inputs"] == ["hour", "day_of_week", "month", "segment", "collision_type"]
    prepared = pd.read_csv(tmp / "run1" / "01_prepare" / "prepared.csv")
    assert "MAIN CAUSE" not in prepared.columns


def test_split_is_by_year_and_folds_use_training_only(pipeline):
    tmp, _ = pipeline
    p = pd.read_csv(tmp / "run1" / "01_prepare" / "prepared.csv")
    assert p.loc[p.split == "train", "year"].between(2007, 2014).all()
    assert p.loc[p.split == "test", "year"].between(2015, 2016).all()
    folds = pd.read_csv(tmp / "run1" / "02_validate" / "folds.csv")
    assert len(folds) == (p.split == "train").sum()


def test_preparation_counts_add_up(pipeline):
    tmp, _ = pipeline
    steps = json.load(open(tmp / "run1" / "01_prepare" / "preparation_steps.json"))["steps"]
    released = steps[0]["records"]
    removed = sum(s["records"] for s in steps[1:-1] if "excluded" in s["step"] or "removed" in s["step"])
    assert released - removed == steps[-1]["records"]


def test_reported_measures_match_confusion_counts(pipeline):
    tmp, _ = pipeline
    m = pd.read_csv(tmp / "run1" / "04_final_test" / "test_metrics.csv")
    m = m[m.subset == "all test"]
    for _, r in m.iterrows():
        assert r.tp + r.fn == r.positives and r.tp + r.fn + r.tn + r.fp == r.n
        assert abs(r.precision - r.tp / (r.tp + r.fp)) < 1e-12
        assert abs(r.recall - r.tp / (r.tp + r.fn)) < 1e-12


def test_selection_cannot_rerun_after_test(pipeline):
    _, cfg = pipeline
    r = run("02_validate", cfg, check=False)
    assert r.returncode == 2


def test_config_change_blocks_test_stage(pipeline, tmp_path):
    tmp, cfg = pipeline
    c = yaml.safe_load(open(cfg))
    c["bootstrap"]["seed"] = 43  # any edit after stage 02
    changed = tmp / "changed.yaml"
    yaml.safe_dump(c, open(changed, "w"), sort_keys=False)
    shutil.copy(cfg, tmp / "orig_backup.yaml")
    shutil.copy(changed, cfg)
    try:
        r = run("04_final_test", cfg, check=False)
        assert r.returncode != 0 and "changed after stage 02" in (r.stdout + r.stderr)
    finally:
        shutil.copy(tmp / "orig_backup.yaml", cfg)


def test_full_rerun_is_identical(pipeline):
    tmp, _ = pipeline
    cfg2 = make_cfg(tmp, "run2")
    for s in STAGES:
        run(s, cfg2)
    for rel in ["04_final_test/test_predictions.csv", "05_bootstrap/bootstrap_summary.json",
                "06_shap/importance_comparison.csv", "02_validate/cv_results_by_fold.csv"]:
        assert (tmp / "run1" / rel).read_bytes() == (tmp / "run2" / rel).read_bytes(), rel
