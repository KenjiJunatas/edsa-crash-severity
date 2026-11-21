"""Stage 04: final fit on all training records and ONE evaluation on the 2015-2016 test records.

Checks that the config is unchanged since stage 02, fits the selected settings on all training
records, scores the test records, and reports measures at the training-selected cutoff and at 0.50,
two baselines, results by test year, and recall within fatal and injury crashes. Writes a lock file
so that stages 02 and 03 cannot be re-run to re-select settings after the test has been seen.
"""
import datetime as _dt

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from common import (TEST_LOCK, binary_metrics, config_hash, get_logger, load_config, load_prepared,
                    make_pipeline, out_dir, outputs_root, read_json, write_json)


def main():
    cfg = load_config()
    log = get_logger(cfg, "04_final_test")
    od = out_dir(cfg, "04_final_test")
    sel_all = read_json(out_dir(cfg, "02_validate") / "selection.json")
    if sel_all["config_sha256"] != config_hash():
        raise SystemExit("config/settings.yaml changed after stage 02. Restore it or rerun from stage 01 "
                         "BEFORE any test evaluation.")
    lock = outputs_root(cfg) / TEST_LOCK
    if lock.exists():
        log.warning("test set was already evaluated at %s; this run reproduces it with the same config",
                    lock.read_text().strip())
    sel = sel_all["selected"]
    seed = cfg["project"]["seed"]
    df = load_prepared(cfg)
    tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
    Xtr, ytr, Xte, yte = tr[cfg["inputs"]], tr["y"].to_numpy(), te[cfg["inputs"]], te["y"].to_numpy()
    log.info("final fit on %d training records; test %d records (%d positive)", len(tr), len(te), yte.sum())

    preds = te[["year", "severity_class", "y"] + cfg["inputs"]].copy().reset_index(drop=True)
    metrics = []
    for model in ["LR", "RF"]:
        pipe = make_pipeline(cfg, model, sel[model]["params"], seed)
        pipe.fit(Xtr, ytr)
        joblib.dump(pipe, od / f"model_{model}.joblib")
        s = pipe.predict_proba(Xte)[:, 1]
        preds[f"score_{model}"] = s
        for label, cut in [("selected_cutoff", sel[model]["cutoff"]), ("cutoff_0.50", cfg["cutoff"]["reference_cutoff"])]:
            m = binary_metrics(yte, s, cut)
            metrics.append({"model": model, "evaluation": label, "subset": "all test", **m})
            for yr in sorted(preds["year"].unique()):
                mask = (preds["year"] == yr).to_numpy()
                metrics.append({"model": model, "evaluation": label, "subset": f"year {yr}",
                                **binary_metrics(yte[mask], s[mask], cut)})
            pred = (s >= cut).astype(int)
            for cls in sorted(preds.loc[preds["y"] == 1, "severity_class"].unique()):
                mask = (preds["severity_class"] == cls).to_numpy()
                metrics.append({"model": model, "evaluation": label, "subset": f"recall within {cls}",
                                "n": int(mask.sum()), "positives": int(mask.sum()), "cutoff": cut,
                                "recall": float(pred[mask].mean()), "tp": int(pred[mask].sum()),
                                "fn": int((1 - pred[mask]).sum())})
        log.info("%s test ROC-AUC %.4f, AP %.4f", model, roc_auc_score(yte, s), average_precision_score(yte, s))

    # baselines
    base = [{"baseline": "always zero (property damage only)", "roc_auc": 0.5,
             "average_precision": float(yte.mean()), "note": "constant score; AP equals the positive share"}]
    rate = tr.groupby("collision_type")["y"].mean()
    s_ct = te["collision_type"].map(rate).fillna(ytr.mean()).to_numpy()
    base.append({"baseline": "collision type only (training severe share)", "roc_auc": float(roc_auc_score(yte, s_ct)),
                 "average_precision": float(average_precision_score(yte, s_ct)), "note": ""})
    preds["score_collision_baseline"] = s_ct

    pd.DataFrame(metrics).to_csv(od / "test_metrics.csv", index=False)
    pd.DataFrame(base).to_csv(od / "baselines.csv", index=False)
    preds.to_csv(od / "test_predictions.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for model, ls in [("LR", "-"), ("RF", "--")]:
        s = preds[f"score_{model}"]
        fpr, tpr, _ = roc_curve(yte, s)
        axes[0].plot(fpr, tpr, ls, color="black", label=f"{model} (AUC {roc_auc_score(yte, s):.3f})")
        p, r, _ = precision_recall_curve(yte, s)
        axes[1].plot(r, p, ls, color="black", label=f"{model} (AP {average_precision_score(yte, s):.3f})")
    axes[0].plot([0, 1], [0, 1], ":", color="grey")
    axes[1].axhline(yte.mean(), linestyle=":", color="grey", label=f"Positive share {yte.mean():.3f}")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(od / "roc_pr_curves.png", dpi=200)
    write_json({"config_sha256": config_hash(), "n_test": int(len(te)), "n_test_positive": int(yte.sum())},
               od / "run_info.json")
    if not lock.exists():
        lock.write_text(_dt.datetime.now().isoformat(timespec="seconds"), encoding="utf8")
    log.info("test evaluation complete; lock at %s", lock)


if __name__ == "__main__":
    main()
