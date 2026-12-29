import streamlit as st
from common import ask_situation, load_bowlers, setup, win_probability

setup("Compare bowlers for the next over")

bowlers = load_bowlers().set_index("bowler")
runs, wickets, balls_left, target = ask_situation()
now = win_probability(runs, wickets, balls_left, target)
st.metric("Win probability of the chasing team", f"{now:.0%}")

chosen = st.multiselect("Bowlers", sorted(bowlers.index))
if chosen and target > runs and balls_left > 0 and wickets < 10:
    balls = min(6, balls_left)
    table = bowlers.loc[chosen, ["balls", "economy", "wickets_per_ball"]].copy()
    table["after"] = [
        win_probability(
            runs + balls * bowlers.at[name, "runs_per_ball"],
            min(wickets + balls * bowlers.at[name, "wickets_per_ball"], 10),
            balls_left - balls,
            target,
        )
        for name in chosen
    ]
    table = table.sort_values("after").rename(
        columns={
            "balls": "Legal balls bowled",
            "economy": "Economy",
            "wickets_per_ball": "Wickets per ball",
            "after": "Chasing team's chance after the over",
        }
    )
    st.dataframe(
        table.style.format("{:.3f}", subset=["Wickets per ball", table.columns[-1]]).format(
            "{:.2f}", subset=["Economy"]
        )
    )
    st.write(f"Best option: **{table.index[0]}**")

st.caption(
    "Assumes each bowler concedes runs and takes wickets at their IPL career average. "
    "Bowlers with fewer than 120 legal balls are not listed."
)
