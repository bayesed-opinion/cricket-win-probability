import json
from pathlib import Path

import pandas as pd
import pytest

from src.bowlers import bowler_table
from src.features import FEATURES, build_chases, situation
from src.lstm import INPUTS, WINDOW, make_windows
from src.prepare_data import exclusion_reason, match_rows
from src.train import split_by_season

MATCH_FILE = Path(__file__).parent / "data" / "1082591.json"


def ball(runs=1, bowler="B", **more):
    return {"batter": "A", "bowler": bowler, "runs": {"batter": runs, "extras": 0, "total": runs}, **more}


def make_match(first, second, winner="Alpha", **outcome):
    """Alpha chases, so it comes first in alphabetical order but bats second."""
    return {
        "info": {
            "dates": ["2024-04-01"],
            "outcome": ({"winner": winner} if winner else {}) | outcome,
        },
        "innings": [
            {"team": "Zulu", "overs": [{"over": 0, "deliveries": first}]},
            {"team": "Alpha", "overs": [{"over": 0, "deliveries": second}]},
        ],
    }


def chase_of(match):
    return build_chases(pd.DataFrame(match_rows(1, match)))


def test_chasing_team_in_a_real_match():
    match = json.loads(MATCH_FILE.read_text(encoding="utf-8"))
    chase = build_chases(pd.DataFrame(match_rows(1082591, match)))
    assert set(chase["batting_team"]) == {"Royal Challengers Bangalore"}
    assert chase["target"].iloc[0] == 208
    assert chase["runs_so_far"].iloc[-1] == 172
    assert not chase["won"].any()


def test_chasing_team_does_not_depend_on_its_name():
    chase = chase_of(make_match([ball(4)], [ball(1), ball(4)]))
    assert set(chase["batting_team"]) == {"Alpha"}
    assert chase["runs_needed"].tolist() == [4, 0]
    assert chase["finished"].tolist() == [0, 1]


def test_wides_and_no_balls_do_not_use_up_a_ball():
    second = [ball(), ball(extras={"wides": 1}), ball(extras={"noballs": 1}), ball(extras={"legbyes": 1})]
    chase = chase_of(make_match([ball(200)], second))
    assert chase["balls_left"].tolist() == [119, 119, 119, 118]


def test_balls_left_is_never_negative():
    chase = chase_of(make_match([ball(200)], [ball(0)] * 122))
    assert chase["balls_left"].min() == 0


def test_retired_hurt_is_not_a_wicket():
    wickets = [{"kind": "retired hurt", "player_out": "A"}]
    chase = chase_of(make_match([ball(200)], [ball(wickets=wickets), ball(wickets=[{"kind": "run out"}])]))
    assert chase["wickets_lost"].tolist() == [0, 1]


def test_matches_that_are_left_out():
    assert exclusion_reason(make_match([ball()], [ball(2)])) is None
    assert exclusion_reason(make_match([ball()], [ball()], winner=None, result="tie")) == "no winner"
    assert exclusion_reason(make_match([ball()], [ball()], method="D/L")) == "reduced target"
    shortened = make_match([ball()], [ball()])
    shortened["innings"][1]["target"] = {"overs": 12, "runs": 90}
    assert exclusion_reason(shortened) == "reduced target"


def test_super_over_is_ignored():
    match = make_match([ball(1)], [ball(2)])
    match["innings"].append(
        {"team": "Alpha", "super_over": True, "overs": [{"over": 0, "deliveries": [ball(6)]}]}
    )
    assert len(match_rows(1, match)) == 2


def test_bowler_is_not_charged_for_byes_or_run_outs():
    first = [
        ball(4, extras={"legbyes": 4}),
        ball(1, wickets=[{"kind": "run out"}]),
        ball(0, wickets=[{"kind": "bowled"}]),
    ]
    table = bowler_table(pd.DataFrame(match_rows(1, make_match(first, [ball(0, bowler="C")]))), min_balls=1)
    row = table.set_index("bowler").loc["B"]
    assert (row["balls"], row["runs"], row["wickets"]) == (3, 1, 1)


def test_no_match_is_on_two_sides_of_the_split():
    chases = pd.DataFrame({"match_id": range(20), "season": range(2007, 2027)})
    parts = [set(part["match_id"]) for part in split_by_season(chases)]
    assert set.union(*parts) == set(range(20))
    assert sum(len(part) for part in parts) == 20


@pytest.mark.parametrize("balls_left, needed, rate", [(12, 20, 10), (1, 30, 36), (0, 5, 30), (120, 0, 0)])
def test_required_rate(balls_left, needed, rate):
    assert situation(100, 3, balls_left, 100 + needed)["required_rate"].iloc[0] == rate


def test_typed_situation_matches_the_training_features():
    chase = chase_of(make_match([ball(99)], [ball(4), ball(1, wickets=[{"kind": "bowled"}])]))
    assert situation(5, 1, 118, 100).iloc[0].tolist() == chase[FEATURES].iloc[-1].tolist()


def test_lstm_windows_start_at_the_first_ball():
    chase = chase_of(make_match([ball(200)], [ball(1)] * 15))
    x, lengths, y = make_windows(chase, 0, 1)
    assert x.shape == (15, WINDOW, len(INPUTS))
    assert lengths.tolist() == [*range(1, 13), 12, 12, 12]
    assert x[-1, -1, INPUTS.index("runs_so_far")] == 15
