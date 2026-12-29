import json

import streamlit as st
from common import RESULTS, setup

setup("IPL Win Probability")

st.write(
    "Estimates the chasing team's chance of winning an IPL match from the score, wickets, balls left "
    "and target. Trained on ball-by-ball data from [Cricsheet](https://cricsheet.org)."
)
st.page_link("pages/1_Replay.py", label="Replay a match")
st.page_link("pages/2_Custom_Prediction.py", label="Predict from a match situation")
st.page_link("pages/3_Strategy.py", label="Compare bowlers for the next over")

results = json.loads(RESULTS.read_text(encoding="utf-8"))
score = results["logistic_regression"]
st.subheader("Accuracy on the 2025 and 2026 seasons")
left, middle, right = st.columns(3)
left.metric("Matches", results["matches"]["test"])
middle.metric("ROC AUC", f"{score['auc']:.2f}")
right.metric("Brier score", f"{score['brier']:.3f}")
