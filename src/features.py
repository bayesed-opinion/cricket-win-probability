"""Describe the state of a chase after each delivery."""

import pandas as pd

from src.paths import CHASES, DELIVERIES

BALLS = 120
MAX_RATE = 36  # Six sixes an over. Keeps the last few balls from producing extreme rates.
FEATURES = ["runs_so_far", "wickets_lost", "balls_left", "runs_needed", "required_rate", "current_rate"]


def add_rates(df):
    balls_bowled = (BALLS - df["balls_left"]).clip(lower=1)
    df["required_rate"] = (6 * df["runs_needed"] / df["balls_left"].clip(lower=1)).clip(0, MAX_RATE)
    df["current_rate"] = (6 * df["runs_so_far"] / balls_bowled).clip(upper=MAX_RATE)
    return df


def situation(runs, wickets, balls_left, target):
    """One row of features for a situation typed in by hand."""
    row = {
        "runs_so_far": runs,
        "wickets_lost": wickets,
        "balls_left": balls_left,
        "runs_needed": max(target - runs, 0),
    }
    return add_rates(pd.DataFrame([row]))[FEATURES]


def build_chases(deliveries):
    chase = deliveries[deliveries["innings"] == 2].copy()
    by_match = chase.groupby("match_id")
    chase["runs_so_far"] = by_match["runs"].cumsum()
    chase["wickets_lost"] = by_match["wicket"].cumsum()
    # An umpire's miscount can produce a seventh legal ball.
    chase["balls_left"] = (BALLS - by_match["is_legal"].cumsum()).clip(lower=0)
    chase["runs_needed"] = (chase["target"] - chase["runs_so_far"]).clip(lower=0)
    chase["won"] = (chase["batting_team"] == chase["winner"]).astype(int)
    # Once the result is settled there is nothing left to predict.
    chase["finished"] = (
        (chase["runs_needed"] == 0) | (chase["balls_left"] == 0) | (chase["wickets_lost"] >= 10)
    ).astype(int)
    return add_rates(chase)


def main():
    chases = build_chases(pd.read_csv(DELIVERIES))
    chases.to_csv(CHASES, index=False)
    print(f"{len(chases):,} deliveries in {chases['match_id'].nunique()} chases")


if __name__ == "__main__":
    main()
