"""Stage 06: SHAP explanations for BOTH fitted models on the test records (Section 3.11).

Logistic Regression: LinearExplainer with an Independent masker over all encoded training records
(contributions on the log-odds scale). Random Forest: TreeExplainer with interventional perturbation
over a fixed random sample of encoded training records (contributions on the probability scale).
Because the scales differ, the two models are compared by each field's SHARE of total mean absolute
contribution and by rank, not by raw values. Encoded columns are summed back to their original field.
Contributions describe the fitted models and are not causes of crash severity.
"""
import matplotlib

matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from common import get_logger, load_config, load_prepared, out_dir, read_json, write_json


def grouped(values: np.ndarray, names: list[str], inputs: list[str]) -> pd.DataFrame:
    out = {}
    for inp in inputs:
        cols = [i for i, n in enumerate(names) if n == inp or n.startswith(inp + "_")]
        out[inp] = values[:, cols].sum(axis=1)
    return pd.DataFrame(out)


def main():
    cfg = load_config()
    log = get_logger(cfg, "06_shap")
    od = out_dir(cfg, "06_shap")
    seed = cfg["project"]["seed"]
    inputs = cfg["inputs"]
    sel = read_json(out_dir(cfg, "02_validate") / "selection.json")["selected"]
    df = load_prepared(cfg)
    tr = df[df["split"] == "train"].reset_index(drop=True)
    preds = pd.read_csv(out_dir(cfg, "04_final_test") / "test_predictions.csv", dtype={c: str for c in inputs})
    Xte = preds[inputs]

    importance, per_record = {}, {}
    for model in ["LR", "RF"]:
        pipe = joblib.load(out_dir(cfg, "04_final_test") / f"model_{model}.joblib")
        pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
        names = list(pre.get_feature_names_out())
        Etr, Ete = pre.transform(tr[inputs]), pre.transform(Xte)
        if model == "LR":
            expl = shap.LinearExplainer(clf, shap.maskers.Independent(Etr, max_samples=len(Etr)))
            sv = expl.shap_values(Ete)
            scale = "log-odds"
        else:
            rng = np.random.default_rng(seed)
            n_bg = min(cfg["shap"]["tree_background_size"], len(Etr))
            bg = Etr[rng.choice(len(Etr), n_bg, replace=False)]
            expl = shap.TreeExplainer(clf, data=shap.maskers.Independent(bg, max_samples=len(bg)),
                                      feature_perturbation="interventional",
                                      model_output="probability")
            sv = expl.shap_values(Ete)
            if isinstance(sv, list):
                sv = sv[1]
            elif sv.ndim == 3:
                sv = sv[:, :, 1]
            scale = "probability"
        sv = np.asarray(sv)
        ev = np.ravel(expl.expected_value)
        ev = float(ev[1] if len(ev) == 2 else ev[0])
        target = clf.decision_function(Ete) if model == "LR" else clf.predict_proba(Ete)[:, 1]
        add_err = float(np.max(np.abs(sv.sum(axis=1) + ev - target)))
        log.info("%s additivity check: max |sum(SHAP) + base - model output| = %.2e", model, add_err)
        if add_err > 1e-4:
            raise SystemExit(f"SHAP additivity check failed for {model}: {add_err}")
        g = grouped(sv, names, inputs)
        g.to_csv(od / f"shap_grouped_test_{model}.csv", index=False)
        per_record[model] = g
        mabs = g.abs().mean()
        importance[model] = pd.DataFrame({"field": inputs, "mean_abs_shap": mabs.values,
                                          "share": (mabs / mabs.sum()).values})
        importance[model]["rank"] = importance[model]["mean_abs_shap"].rank(ascending=False, method="min").astype(int)
        importance[model]["scale"] = scale
        importance[model].to_csv(od / f"global_importance_{model}.csv", index=False)
        # mean contribution of each category (e.g. segment = Makati) among test records having it
        rows = []
        for inp in inputs:
            for cat, idx in Xte.groupby(inp).groups.items():
                rows.append({"field": inp, "category": cat, "n_test": len(idx),
                             "mean_shap": float(g.loc[idx, inp].mean())})
        pd.DataFrame(rows).sort_values(["field", "mean_shap"], ascending=[True, False]).to_csv(
            od / f"category_contributions_{model}.csv", index=False)
        log.info("%s importance shares: %s", model, dict(zip(inputs, np.round(importance[model]["share"], 3))))

    comp = importance["LR"][["field", "share", "rank"]].merge(
        importance["RF"][["field", "share", "rank"]], on="field", suffixes=("_LR", "_RF"))
    comp.to_csv(od / "importance_comparison.csv", index=False)
    rho = float(pd.Series(comp["rank_LR"]).corr(pd.Series(comp["rank_RF"]), method="spearman"))
    write_json({"spearman_rank_correlation_of_field_importance": rho,
                "note": "LR on log-odds scale, RF on probability scale; compared by share and rank only"},
               od / "importance_agreement.json")

    # local examples: fixed random picks per confusion cell at each model's selected cutoff
    rng = np.random.default_rng(seed)
    local = []
    for model in ["LR", "RF"]:
        pred = (preds[f"score_{model}"] >= sel[model]["cutoff"]).astype(int)
        cell = np.select([(preds.y == 1) & (pred == 1), (preds.y == 0) & (pred == 1),
                          (preds.y == 1) & (pred == 0), (preds.y == 0) & (pred == 0)], ["TP", "FP", "FN", "TN"], default="")
        for c in ["TP", "FP", "FN", "TN"]:
            idx = np.where(cell == c)[0]
            for i in rng.choice(idx, min(cfg["shap"]["local_examples_per_cell"], len(idx)), replace=False):
                local.append({"model": model, "cell": c, "test_row": int(i), "score": float(preds.loc[i, f"score_{model}"]),
                              **{f"in_{k}": preds.loc[i, k] for k in inputs},
                              **{f"shap_{k}": float(per_record[model].loc[i, k]) for k in inputs}})
    pd.DataFrame(local).to_csv(od / "local_examples.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, model, name in zip(axes, ["LR", "RF"], ["Logistic Regression", "Random Forest"]):
        imp = importance[model].sort_values("share")
        labels = {"hour": "Hour of day", "day_of_week": "Day of week", "month": "Month",
                  "segment": "Road segment", "collision_type": "Collision type"}
        ax.barh([labels[f] for f in imp["field"]], imp["share"], color="grey", edgecolor="black")
        ax.set_title(name)
        ax.set_xlabel("Share of mean |SHAP|")
    fig.tight_layout()
    fig.savefig(od / "global_importance.png", dpi=200)
    log.info("Spearman rank correlation of field importance (LR vs RF): %.3f", rho)


if __name__ == "__main__":
    main()
