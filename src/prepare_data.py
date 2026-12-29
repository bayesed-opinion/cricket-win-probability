"""Turn Cricsheet match files into one row per delivery."""

import json

import pandas as pd

from src.paths import DELIVERIES, RAW

NOT_OUT = {"retired hurt", "retired not out"}
BOWLER_WICKETS = {"bowled", "caught", "caught and bowled", "lbw", "stumped", "hit wicket"}


def exclusion_reason(match):
    """Why a match cannot be used to learn a normal 120-ball chase, or None if it can."""
    outcome = match["info"].get("outcome", {})
    if "winner" not in outcome:
        return "no winner"
    if "method" in outcome:
        return "reduced target"
    innings = regular_innings(match)
    if len(innings) != 2:
        return "incomplete"
    if innings[1].get("target", {}).get("overs", 20) != 20:
        return "reduced target"
    return None


def regular_innings(match):
    return [innings for innings in match["innings"] if not innings.get("super_over")]


def match_rows(match_id, match):
    """List the deliveries in playing order. The innings number comes from the file, not from team names."""
    info = match["info"]
    innings = regular_innings(match)
    first_total = sum(ball["runs"]["total"] for over in innings[0]["overs"] for ball in over["deliveries"])
    target = innings[1].get("target", {}).get("runs", first_total + 1)
    rows = []
    for number, played in enumerate(innings, start=1):
        for over in played["overs"]:
            for ball in over["deliveries"]:
                extras = ball.get("extras", {})
                kinds = {wicket["kind"] for wicket in ball.get("wickets", [])}
                not_bowlers = sum(extras.get(kind, 0) for kind in ("byes", "legbyes", "penalty"))
                rows.append(
                    {
                        "match_id": match_id,
                        "date": info["dates"][0],
                        "season": int(info["dates"][0][:4]),
                        "venue": info.get("venue", ""),
                        "innings": number,
                        "batting_team": played["team"],
                        "over": over["over"],
                        "bowler": ball["bowler"],
                        "runs": ball["runs"]["total"],
                        "bowler_runs": ball["runs"]["total"] - not_bowlers,
                        "is_legal": int("wides" not in extras and "noballs" not in extras),
                        "wicket": len(kinds - NOT_OUT),
                        "bowler_wicket": len(kinds & BOWLER_WICKETS),
                        "target": target,
                        "winner": info["outcome"]["winner"],
                    }
                )
    return rows


def main():
    files = sorted(RAW.glob("*.json"))
    if not files:
        raise SystemExit(f"No match files in {RAW}. Run: python scripts/download_data.py")
    rows, excluded = [], {}
    for file in files:
        match = json.loads(file.read_text(encoding="utf-8"))
        reason = exclusion_reason(match)
        if reason:
            excluded[reason] = excluded.get(reason, 0) + 1
        else:
            rows += match_rows(int(file.stem), match)
    deliveries = pd.DataFrame(rows)
    deliveries.to_csv(DELIVERIES, index=False)
    counts = {"matches": int(deliveries["match_id"].nunique()), "excluded": excluded}
    print(f"{counts['matches']} matches, {len(deliveries):,} deliveries. Excluded: {excluded}")
    return counts


if __name__ == "__main__":
    main()
