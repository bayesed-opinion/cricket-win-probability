import pandas as pd
import streamlit as st
from common import ask_situation, setup, win_probability

setup("Predict from a match situation")

runs, wickets, balls_left, target = ask_situation()
st.metric("Win probability of the chasing team", f"{win_probability(runs, wickets, balls_left, target):.0%}")

if target > runs and balls_left > 6 and wickets < 10:
    st.subheader("After the next over")
    table = pd.DataFrame(
        {
            f"{lost} wickets lost": [
                win_probability(runs + scored, wickets + lost, balls_left - 6, target) for scored in range(25)
            ]
            for lost in range(min(3, 11 - wickets))
        }
    )
    st.line_chart(table, x_label="Runs scored in the over", y_label="Win probability")
