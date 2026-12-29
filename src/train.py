"""Train on older seasons, tune on 2023 and 2024, and test on 2025 and 2026."""

import json

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import lstm
from src.features import FEATURES
from src.paths import CALIBRATION, CHASES, LSTM, MODEL, RESULTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VALID_SEASONS = (2023, 2024)
TEST_SEASONS = (2025, 2026)


def split_by_season(chases):
    """Whole matches stay on one side, because a season belongs to one split only."""
    valid = chases["season"].isin(VALID_SEASONS)
    test = chases["season"].isin(TEST_SEASONS)
    return chases[~valid & ~test], chases[valid], chases[test]


def scores(y, p):
    return {"auc": round(roc_auc_score(y, p), 4), "brier": round(brier_score_loss(y, p), 4)}


def auc_interval(y, p, matches, other=None, rounds=500, seed=0):
    """95% interval from resampling matches, since deliveries of one match are not independent."""
    rng = np.random.default_rng(seed)
    rows = [np.flatnonzero(matches == match) for match in np.unique(matches)]
    values = []
    for _ in range(rounds):
        i = np.concatenate([rows[k] for k in rng.integers(len(rows), size=len(rows))])
        value = roc_auc_score(y[i], p[i])
        values.append(value - roc_auc_score(y[i], other[i]) if other is not None else value)
    return [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]


def fit_logistic(chases):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(
        chases[FEATURES], chases["won"]
    )


def auc_by_season(live, first=2018):
    """Score each season with a model trained only on the seasons before it."""
    result = {}
    for season in range(first, int(live["season"].max()) + 1):
        now = live[live["season"] == season]
        p = fit_logistic(live[live["season"] < season]).predict_proba(now[FEATURES])[:, 1]
        result[str(season)] = round(roc_auc_score(now["won"], p), 3)
    return result


def plot_calibration(y, predictions):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="0.7", linestyle="--")
    for name, p in predictions.items():
        actual, predicted = calibration_curve(y, p, n_bins=10)
        ax.plot(predicted, actual, marker="o", label=name)
    ax.set(xlabel="Predicted win probability", ylabel="Share of chases won", title="2025 and 2026 seasons")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CALIBRATION, dpi=130)


def main(counts=None):
    chases = pd.read_csv(CHASES)
    train, valid, test = split_by_season(chases)
    live = {
        name: part[part["finished"] == 0]
        for name, part in [("train", train), ("valid", valid), ("test", test)]
    }

    logistic = fit_logistic(live["train"])

    mean = train[lstm.INPUTS].mean().to_numpy()
    std = train[lstm.INPUTS].std().to_numpy()
    windows = [lstm.make_windows(part, mean, std) for part in (train, valid, test)]
    network = lstm.train(windows[0], windows[1])

    y = live["test"]["won"].to_numpy()
    matches = live["test"]["match_id"].to_numpy()
    base_rate = live["train"]["won"].mean()
    p_logistic = logistic.predict_proba(live["test"][FEATURES])[:, 1]
    p_lstm = lstm.predict(network, *windows[2][:2])
    results = {
        "matches": {name: int(part["match_id"].nunique()) for name, part in live.items()},
        "test_deliveries": len(y),
        "always_base_rate": {"brier": round(brier_score_loss(y, np.full(len(y), base_rate)), 4)},
        "logistic_regression": scores(y, p_logistic) | {"auc_95": auc_interval(y, p_logistic, matches)},
        "lstm": scores(y, p_lstm) | {"auc_95": auc_interval(y, p_lstm, matches)},
        "auc_lstm_minus_logistic_95": auc_interval(y, p_lstm, matches, other=p_logistic),
        "logistic_auc_by_season": auc_by_season(chases[chases["finished"] == 0]),
    }
    if counts:
        results = {"data": counts} | results
    joblib.dump(logistic, MODEL)
    torch.save({"state": network.state_dict(), "mean": mean.tolist(), "std": std.tolist()}, LSTM)
    RESULTS.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    plot_calibration(y, {"Logistic regression": p_logistic, "LSTM": p_lstm})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
