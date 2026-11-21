"""EDSA Crash Severity Risk Dashboard (local research demonstration).

Run from the project folder:  streamlit run app/dashboard.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import load_config, load_prepared, out_dir, read_json  # noqa: E402

cfg = load_config()
meta = read_json(out_dir(cfg, "07_dashboard_assets") / "dashboard_meta.json")
grid = pd.read_csv(out_dir(cfg, "07_dashboard_assets") / "risk_grid_segment_hour.csv", dtype={"hour": str})
pipe = joblib.load(out_dir(cfg, "04_final_test") / f"model_{meta['model']}.joblib")
inputs, cats = meta["inputs"], meta["categories"]
NAMES = {"LR": "Logistic Regression", "RF": "Random Forest"}
LABELS = {"hour": "Hour of day", "day_of_week": "Day of week", "month": "Month", "segment": "Road segment",
          "collision_type": "Collision type"}

st.set_page_config(page_title="EDSA Crash Severity Risk", layout="wide")
st.title("EDSA Crash Severity Risk Dashboard")
st.warning("Research demonstration only. Based on EDSA crash records from 2007 to 2016. "
           "Not a dispatch, enforcement, or emergency tool.")
st.caption(f"Model: {NAMES[meta['model']]} (selected from validation results). "
           f"Cutoff: {meta['cutoff']:.3f}.")

tab1, tab2 = st.tabs(["Score a crash report", "Risk by segment and hour"])
with tab1:
    cols = st.columns(len(inputs))
    choice = {k: c.selectbox(LABELS[k], cats[k]) for k, c in zip(inputs, cols)}
    X = pd.DataFrame([choice])[inputs]
    score = float(pipe.predict_proba(X)[:, 1][0])
    st.metric("Model score for injury or fatal crash", f"{score:.3f}",
              "Above cutoff" if score >= meta["cutoff"] else "Below cutoff", delta_color="off")

    @st.cache_resource
    def explainer():
        pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
        tr = load_prepared(cfg)
        Etr = pre.transform(tr.loc[tr["split"] == "train", inputs])
        if meta["model"] == "LR":
            return shap.LinearExplainer(clf, shap.maskers.Independent(Etr, max_samples=len(Etr))), "log-odds"
        rng = np.random.default_rng(cfg["project"]["seed"])
        bg = Etr[rng.choice(len(Etr), min(cfg["shap"]["tree_background_size"], len(Etr)), replace=False)]
        return shap.TreeExplainer(clf, data=shap.maskers.Independent(bg, max_samples=len(bg)),
                                  feature_perturbation="interventional",
                                  model_output="probability"), "probability"

    expl, scale = explainer()
    pre = pipe.named_steps["pre"]
    sv = expl.shap_values(pre.transform(X))
    sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if np.ndim(sv) == 3 else sv)
    names = list(pre.get_feature_names_out())
    contrib = {k: float(np.asarray(sv)[0, [i for i, n in enumerate(names) if n.startswith(k + "_")]].sum())
               for k in inputs}
    st.subheader(f"Contribution of each input (SHAP, {scale} scale)")
    st.bar_chart(pd.Series({LABELS[k]: v for k, v in contrib.items()}))
    st.caption("Contributions describe the model's behavior relative to the training records; they are not causes.")

with tab2:
    pivot = grid.pivot(index="segment", columns="hour", values="mean_score")
    st.dataframe(pivot.style.format("{:.3f}").background_gradient(cmap="Greys", axis=None), use_container_width=True)
    st.caption("Average model score with other inputs drawn from the training records. "
               "Describes the model, not observed crash counts.")
