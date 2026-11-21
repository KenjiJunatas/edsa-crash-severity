"""Stage 05: paired bootstrap of the fixed test predictions (Section 3.10).

Resamples test records with replacement 2,000 times within each outcome group (seed 42). Both models
are scored on the same resampled records in every repetition. Reports percentile 95% intervals for
each model's ROC-AUC and average precision and for the RF-minus-LR differences.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from common import get_logger, load_config, out_dir, write_json


def main():
    cfg = load_config()
    log = get_logger(cfg, "05_bootstrap")
    od = out_dir(cfg, "05_bootstrap")
    p = pd.read_csv(out_dir(cfg, "04_final_test") / "test_predictions.csv")
    y, lr, rf = p["y"].to_numpy(), p["score_LR"].to_numpy(), p["score_RF"].to_numpy()
    b = cfg["bootstrap"]
    rng = np.random.default_rng(b["seed"])
    idx0, idx1 = np.where(y == 0)[0], np.where(y == 1)[0]
    rows = []
    for r in range(b["repetitions"]):
        s = np.concatenate([rng.choice(idx0, len(idx0), replace=True), rng.choice(idx1, len(idx1), replace=True)])
        ys = y[s]
        a_lr, a_rf = roc_auc_score(ys, lr[s]), roc_auc_score(ys, rf[s])
        ap_lr, ap_rf = average_precision_score(ys, lr[s]), average_precision_score(ys, rf[s])
        rows.append({"rep": r, "auc_LR": a_lr, "auc_RF": a_rf, "auc_diff_RF_minus_LR": a_rf - a_lr,
                     "ap_LR": ap_lr, "ap_RF": ap_rf, "ap_diff_RF_minus_LR": ap_rf - ap_lr})
    res = pd.DataFrame(rows)
    res.to_csv(od / "bootstrap_replicates.csv", index=False)
    lo, hi = 100 * b["alpha"] / 2, 100 * (1 - b["alpha"] / 2)
    point = {"auc_LR": roc_auc_score(y, lr), "auc_RF": roc_auc_score(y, rf),
             "ap_LR": average_precision_score(y, lr), "ap_RF": average_precision_score(y, rf)}
    point["auc_diff_RF_minus_LR"] = point["auc_RF"] - point["auc_LR"]
    point["ap_diff_RF_minus_LR"] = point["ap_RF"] - point["ap_LR"]
    summary = {k: {"point": float(point[k]), "lower": float(np.percentile(res[k], lo)),
                   "upper": float(np.percentile(res[k], hi))} for k in point}
    summary["_settings"] = {"repetitions": b["repetitions"], "seed": b["seed"], "stratified_by": "outcome",
                            "interval": "percentile", "level": 1 - b["alpha"]}
    write_json(summary, od / "bootstrap_summary.json")
    for k in ["auc_diff_RF_minus_LR", "ap_diff_RF_minus_LR"]:
        log.info("%s: %.4f [%.4f, %.4f]", k, summary[k]["point"], summary[k]["lower"], summary[k]["upper"])


if __name__ == "__main__":
    main()
