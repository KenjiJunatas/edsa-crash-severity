"""Stage 03: learning curves within the training years, using the selected settings (Section 3.8).

Within each validation fold, the model is fitted on 25%, 50%, 75%, and 100% of that fold's fitting
records, while the validation fold stays fixed. Smaller sizes use outcome-stratified draws with seeds
42, 43, and 44; the full size is used once per fold. Both models use identical fitting subsets.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import (get_logger, load_config, load_prepared, make_pipeline, out_dir, read_json,
                    refuse_if_test_evaluated)


def stratified_subset(y: np.ndarray, idx: np.ndarray, frac: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    parts = []
    for cls in (0, 1):
        members = idx[y[idx] == cls]
        n = max(1, int(round(frac * len(members))))
        parts.append(rng.choice(members, size=n, replace=False))
    return np.sort(np.concatenate(parts))


def main():
    cfg = load_config()
    log = get_logger(cfg, "03_learning_curves")
    refuse_if_test_evaluated(cfg, log)
    od = out_dir(cfg, "03_learning_curves")
    sel = read_json(out_dir(cfg, "02_validate") / "selection.json")["selected"]
    folds = pd.read_csv(out_dir(cfg, "02_validate") / "folds.csv")["fold"].to_numpy()
    df = load_prepared(cfg)
    tr = df[df["split"] == "train"].reset_index(drop=True)
    X, y = tr[cfg["inputs"]], tr["y"].to_numpy()
    seed = cfg["project"]["seed"]
    rows = []
    for k in range(cfg["validation"]["n_folds"]):
        fit_idx, va = np.where(folds != k)[0], folds == k
        for frac in cfg["learning_curves"]["fractions"]:
            draws = [None] if frac >= 1 else cfg["learning_curves"]["seeds"]
            for d in draws:
                sub = fit_idx if d is None else stratified_subset(y, fit_idx, frac, d)
                for model in ["LR", "RF"]:
                    pipe = make_pipeline(cfg, model, sel[model]["params"], seed)
                    pipe.fit(X.iloc[sub], y[sub])
                    rows.append({"model": model, "fold": k, "fraction": frac, "draw_seed": d, "n_fit": len(sub),
                                 "fit_roc_auc": roc_auc_score(y[sub], pipe.predict_proba(X.iloc[sub])[:, 1]),
                                 "val_roc_auc": roc_auc_score(y[va], pipe.predict_proba(X[va])[:, 1])})
        log.info("fold %d done", k)
    res = pd.DataFrame(rows)
    res.to_csv(od / "learning_curves_by_fit.csv", index=False)
    summ = res.groupby(["model", "fraction"]).agg(
        n_fit_mean=("n_fit", "mean"), fits=("n_fit", "size"),
        fit_mean=("fit_roc_auc", "mean"), fit_sd=("fit_roc_auc", "std"),
        val_mean=("val_roc_auc", "mean"), val_sd=("val_roc_auc", "std")).reset_index()
    summ.to_csv(od / "learning_curves_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, model, name in zip(axes, ["LR", "RF"], ["Logistic Regression", "Random Forest"]):
        s = summ[summ["model"] == model]
        for col, lab, ls in [("fit", "Fitting", "--"), ("val", "Validation", "-")]:
            ax.errorbar(s["n_fit_mean"], s[f"{col}_mean"], yerr=s[f"{col}_sd"].fillna(0), label=lab,
                        linestyle=ls, marker="o", color="black", capsize=3)
        ax.set_title(name)
        ax.set_xlabel("Fitting records")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("ROC-AUC")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(od / "learning_curves.png", dpi=200)
    log.info("wrote learning curves")


if __name__ == "__main__":
    main()
