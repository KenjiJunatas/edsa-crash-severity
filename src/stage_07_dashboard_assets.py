"""Stage 07: assets for the local Crash Severity Risk Dashboard (Section 3.13).

Uses the dashboard model chosen in stage 02 from validation results only. Writes the input category
lists, the cutoff, and a segment-by-hour table of average predicted score. Each cell averages the
model score over the TRAINING distribution of the other inputs (day, month, collision type), so the
table describes the model, not observed crash counts.
"""
import joblib
import numpy as np
import pandas as pd

from common import get_logger, load_config, load_prepared, out_dir, read_json, write_json


def main():
    cfg = load_config()
    log = get_logger(cfg, "07_dashboard_assets")
    od = out_dir(cfg, "07_dashboard_assets")
    sel = read_json(out_dir(cfg, "02_validate") / "selection.json")
    model = sel["dashboard_model"]
    pipe = joblib.load(out_dir(cfg, "04_final_test") / f"model_{model}.joblib")
    cats = read_json(out_dir(cfg, "01_prepare") / "categories.json")
    df = load_prepared(cfg)
    tr = df[df["split"] == "train"].reset_index(drop=True)
    rng = np.random.default_rng(cfg["project"]["seed"])
    base = tr.iloc[rng.choice(len(tr), min(2000, len(tr)), replace=False)][cfg["inputs"]].reset_index(drop=True)
    rows = []
    for seg in cats["categories"]["segment"]:
        for hr in cats["categories"]["hour"]:
            X = base.copy()
            X["segment"], X["hour"] = seg, hr
            rows.append({"segment": seg, "hour": hr, "mean_score": float(pipe.predict_proba(X)[:, 1].mean())})
    grid = pd.DataFrame(rows)
    grid.to_csv(od / "risk_grid_segment_hour.csv", index=False)
    write_json({"model": model, "cutoff": sel["selected"][model]["cutoff"], "inputs": cfg["inputs"],
                "categories": cats["categories"], "data_period": "2007-2016 (training 2007-2014)"},
               od / "dashboard_meta.json")
    log.info("dashboard assets written for %s", model)


if __name__ == "__main__":
    main()
