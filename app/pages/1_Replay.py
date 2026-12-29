import streamlit as st
from common import chance, load_chases, setup

setup("Replay a match")

chases = load_chases()
season = st.selectbox("Season", sorted(chases["season"].unique(), reverse=True))
matches = chases[chases["season"] == season].groupby("match_id").first().sort_values("date")
match_id = st.selectbox(
    "Match",
    matches.index,
    format_func=lambda i: (
        f"{matches.at[i, 'date']}: {matches.at[i, 'batting_team']} chasing "
        f"{matches.at[i, 'target']}, {matches.at[i, 'venue']}"
    ),
)

match = chases[chases["match_id"] == match_id].reset_index(drop=True)
match.index += 1
match["chance"] = chance(match)
team = match["batting_team"].iloc[0]

st.subheader(f"Win probability of {team}")
st.line_chart(match["chance"], x_label="Delivery", y_label="Win probability")
st.write(f"Winner: {match['winner'].iloc[0]}")

st.subheader("Biggest changes")
change = match["chance"].diff()
for i in change.abs().nlargest(3).index:
    ball = match.loc[i]
    event = "wicket" if ball["wicket"] else f"{ball['runs']} runs"
    st.write(f"Over {ball['over'] + 1}, {ball['bowler']}, {event}: {change[i]:+.0%}")
