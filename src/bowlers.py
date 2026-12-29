"""Runs and wickets per legal ball for each bowler."""

import pandas as pd

from src.paths import BOWLERS, DELIVERIES

MIN_BALLS = 120


def bowler_table(deliveries, min_balls=MIN_BALLS):
    table = deliveries.groupby("bowler").agg(
        balls=("is_legal", "sum"), runs=("bowler_runs", "sum"), wickets=("bowler_wicket", "sum")
    )
    table = table[table["balls"] >= min_balls]
    table["runs_per_ball"] = table["runs"] / table["balls"]
    table["wickets_per_ball"] = table["wickets"] / table["balls"]
    table["economy"] = 6 * table["runs_per_ball"]
    return table.sort_values("economy").reset_index()


def main():
    table = bowler_table(pd.read_csv(DELIVERIES))
    table.to_csv(BOWLERS, index=False)
    print(f"{len(table)} bowlers with at least {MIN_BALLS} legal balls")


if __name__ == "__main__":
    main()
