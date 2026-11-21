"""Stage 02: five-fold validation on the TRAINING years only (Sections 3.5 to 3.7).

For every candidate setting of each model, fit on four folds and score the fifth, rotating through
all five. Select the setting with the highest mean validation ROC-AUC (exact ties broken by the
documented rule). From the selected setting's out-of-fold predictions, choose the cutoff that
maximizes F1 of the positive class. Choose the dashboard model by the higher selected-setting mean
validation ROC-AUC (exact tie favors Logistic Regression). The test records are never loaded into
any model here. A hash of the config is stored so that stage 04 can confirm nothing changed.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import (candidate_grid, config_hash, get_logger, load_config, load_prepared, make_pipeline,
                    out_dir, refuse_if_test_evaluated, tie_key, write_json)


def main():
    cfg = load_config()
    log = get_logger(cfg, "02_validate")
    refuse_if_test_evaluated(cfg, log)
    od = out_dir(cfg, "02_validate")
    seed = cfg["project"]["seed"]
    df = load_prepared(cfg)
    tr = df[df["split"] == "train"].reset_index(drop=True)
    X, y = tr[cfg["inputs"]], tr["y"].to_numpy()
    log.info("training records: %d (%d positive); test records are not used in this stage", len(tr), y.sum())

    skf = StratifiedKFold(n_splits=cfg["validation"]["n_folds"], shuffle=True, random_state=seed)
    folds = np.empty(len(tr), dtype=int)
    for k, (_, va) in enumerate(skf.split(X, y)):
        folds[va] = k
    pd.DataFrame({"row": np.arange(len(tr)), "fold": folds, "y": y}).to_csv(od / "folds.csv", index=False)

    rows, oof_store, selected = [], {}, {}
    for model in ["LR", "RF"]:
        best = None
        for params in candidate_grid(cfg, model):
            oof = np.zeros(len(tr))
            for k in range(cfg["validation"]["n_folds"]):
                fit, va = folds != k, folds == k
                pipe = make_pipeline(cfg, model, params, seed)
                pipe.fit(X[fit], y[fit])
                s_fit = pipe.predict_proba(X[fit])[:, 1]
                s_va = pipe.predict_proba(X[va])[:, 1]
                oof[va] = s_va
                rows.append({"model": model, **params, "fold": k,
                             "fit_roc_auc": roc_auc_score(y[fit], s_fit),
                             "val_roc_auc": roc_auc_score(y[va], s_va)})
            mean_val = float(np.mean([r["val_roc_auc"] for r in rows if r["model"] == model
                                      and all(r.get(p) == v for p, v in params.items())]))
            key = (-mean_val, tie_key(model, params))
            oof_store[(model, tuple(sorted(params.items())))] = oof
            log.info("%s %s mean validation ROC-AUC %.6f", model, params, mean_val)
            if best is None or key < best[0]:
                best = (key, params, mean_val)
        selected[model] = {"params": best[1], "mean_val_roc_auc": best[2]}

    cv = pd.DataFrame(rows)
    cv.to_csv(od / "cv_results_by_fold.csv", index=False)
    grp_cols = ["model"] + [c for c in ["C", "n_estimators", "max_depth", "min_samples_leaf"] if c in cv]
    summary = (cv.groupby(grp_cols, dropna=False)[["fit_roc_auc", "val_roc_auc"]]
               .agg(["mean", "std"]).reset_index())
    summary.columns = ["_".join([c for c in col if c]) for col in summary.columns]
    summary.to_csv(od / "cv_summary.csv", index=False)

    oof_out = pd.DataFrame({"row": np.arange(len(tr)), "y": y, "fold": folds})
    for model in ["LR", "RF"]:
        params = selected[model]["params"]
        oof = oof_store[(model, tuple(sorted(params.items())))]
        oof_out[f"oof_{model}"] = oof
        prec, rec, thr = precision_recall_curve(y, oof)
        f1 = np.where(prec[:-1] + rec[:-1] > 0, 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1]), 0)
        i = int(np.argmax(f1))  # first maximum = lowest threshold among ties
        selected[model]["cutoff"] = float(thr[i])
        selected[model]["oof_f1_at_cutoff"] = float(f1[i])
        selected[model]["oof_roc_auc"] = float(roc_auc_score(y, oof))
        log.info("%s selected %s; cutoff %.6f (out-of-fold F1 %.4f)", model, params, thr[i], f1[i])
    oof_out.to_csv(od / "oof_predictions.csv", index=False)

    lr, rf = selected["LR"]["mean_val_roc_auc"], selected["RF"]["mean_val_roc_auc"]
    dashboard_model = "RF" if rf > lr else "LR"
    write_json({"selected": selected, "dashboard_model": dashboard_model,
                "dashboard_rule": "higher selected-setting mean validation ROC-AUC; exact tie favors LR",
                "config_sha256": config_hash(), "n_train": int(len(tr)), "n_train_positive": int(y.sum())},
               od / "selection.json")
    log.info("dashboard model (validation only): %s", dashboard_model)


if __name__ == "__main__":
    main()
