import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features import FEATURES, situation  # noqa: E402
from src.paths import BOWLERS, CHASES, MODEL, RESULTS  # noqa: E402

__all__ = ["RESULTS", "ask_situation", "chance", "load_bowlers", "load_chases", "setup", "win_probability"]


def setup(title):
    st.set_page_config(page_title=title)
    st.title(title)


@st.cache_resource
def load_model():
    return joblib.load(MODEL)


def read_data(path):
    if not path.exists():
        st.info("Run `python scripts/download_data.py` and `python -m src.pipeline` first to build the data.")
        st.stop()
    return pd.read_csv(path)


@st.cache_data
def load_chases():
    return read_data(CHASES)


@st.cache_data
def load_bowlers():
    return read_data(BOWLERS)


def chance(rows):
    """The model's estimate, except where the match is already decided."""
    p = pd.Series(load_model().predict_proba(rows[FEATURES])[:, 1], index=rows.index)
    p[(rows["balls_left"] <= 0) | (rows["wickets_lost"] >= 10)] = 0.0
    p[rows["runs_needed"] <= 0] = 1.0
    return p


def win_probability(runs, wickets, balls_left, target):
    return float(chance(situation(runs, wickets, balls_left, target)).iloc[0])


def ask_situation():
    left, right = st.columns(2)
    target = left.number_input("Target", 1, 400, 180)
    runs = right.number_input("Runs scored", 0, 400, 150)
    wickets = left.number_input("Wickets lost", 0, 10, 5)
    balls_left = right.number_input("Balls left", 0, 120, 24)
    st.write(f"{max(target - runs, 0)} runs needed from {balls_left} balls.")
    return runs, wickets, balls_left, target
