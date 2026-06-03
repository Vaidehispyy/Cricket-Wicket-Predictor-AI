import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# LOAD FILES
# -----------------------------

model = joblib.load("wicket_model.pkl")
batter_encoder = joblib.load("batter_encoder.pkl")
bowler_encoder = joblib.load("bowler_encoder.pkl")

rivalry_df = pd.read_csv("bowler_batter_rivalry.csv")

# -----------------------------
# PAGE
# -----------------------------

st.set_page_config(
    page_title="WicketSense AI",
    page_icon="🏏",
    layout="wide"
)

st.title("🏏 WicketSense AI")
st.subheader("Bowler vs Batter Intelligence Engine")

# -----------------------------
# PLAYERS
# -----------------------------

batters = sorted(list(batter_encoder.classes_))
bowlers = sorted(list(bowler_encoder.classes_))

col1, col2 = st.columns(2)

with col1:
    batter = st.selectbox(
        "Select Batter",
        batters
    )

    bowler = st.selectbox(
        "Select Bowler",
        bowlers
    )

    over = st.slider(
        "Current Over",
        1,
        20,
        15
    )

with col2:
    team_runs = st.number_input(
        "Team Runs",
        0,
        300,
        150
    )

    team_wicket = st.slider(
        "Wickets Fallen",
        0,
        10,
        4
    )

    batter_runs = st.number_input(
        "Batter Runs",
        0,
        200,
        40
    )

    batter_balls = st.number_input(
        "Balls Faced",
        1,
        150,
        30
    )

# -----------------------------
# RIVALRY LOOKUP
# -----------------------------

rivalry = rivalry_df[
    (rivalry_df["bowler"] == bowler)
    &
    (rivalry_df["batter"] == batter)
]

if not rivalry.empty:

    dismissals_vs_batter = float(
        rivalry["dismissals_vs_batter"].iloc[0]
    )

    runs_vs_bowler = float(
        rivalry["runs_vs_bowler"].iloc[0]
    )

    balls_vs_bowler = float(
        rivalry["balls_vs_bowler"].iloc[0]
    )

    strike_rate_vs_bowler = float(
        rivalry["strike_rate_vs_bowler"].iloc[0]
    )

else:

    dismissals_vs_batter = 0
    runs_vs_bowler = 0
    balls_vs_bowler = 1
    strike_rate_vs_bowler = 0

# -----------------------------
# DISPLAY RIVALRY
# -----------------------------

st.markdown("### 📊 Rivalry Statistics")

r1, r2, r3, r4 = st.columns(4)

r1.metric(
    "Dismissals",
    int(dismissals_vs_batter)
)

r2.metric(
    "Runs",
    int(runs_vs_bowler)
)

r3.metric(
    "Balls",
    int(balls_vs_bowler)
)

r4.metric(
    "Strike Rate",
    round(strike_rate_vs_bowler, 2)
)

# -----------------------------
# PREDICT
# -----------------------------

if st.button("Predict Wicket Probability"):

    sample = pd.DataFrame({

        "batter": [
            batter_encoder.transform([batter])[0]
        ],

        "bowler": [
            bowler_encoder.transform([bowler])[0]
        ],

        "over": [over],
        "team_runs": [team_runs],
        "team_wicket": [team_wicket],
        "batter_runs": [batter_runs],
        "batter_balls": [batter_balls],

        "dismissals_vs_batter": [
            dismissals_vs_batter
        ],

        "runs_vs_bowler": [
            runs_vs_bowler
        ],

        "balls_vs_bowler": [
            balls_vs_bowler
        ],

        "strike_rate_vs_bowler": [
            strike_rate_vs_bowler
        ]
    })

    probability = model.predict_proba(sample)[0][1]

    st.markdown("---")

    st.metric(
        "🎯 Wicket Probability",
        f"{probability * 100:.2f}%"
    )

    if probability > 0.6:
        st.error("⚠️ HIGH WICKET RISK")
    elif probability > 0.3:
        st.warning("🟡 MODERATE WICKET RISK")
    else:
        st.success("🟢 LOW WICKET RISK")

    st.markdown("## 🤖 AI Analysis")

    reasons = []

    if dismissals_vs_batter >= 3:
        reasons.append(
            f"Bowler has dismissed batter {int(dismissals_vs_batter)} times."
        )

    if over >= 16:
        reasons.append(
            "Death over pressure detected."
        )

    if team_wicket >= 5:
        reasons.append(
            "Batting side already lost several wickets."
        )

    if strike_rate_vs_bowler < 110:
        reasons.append(
            "Batter historically scores slowly against this bowler."
        )

    if len(reasons) == 0:
        reasons.append(
            "No strong risk indicators detected."
        )

    for reason in reasons:
        st.write("•", reason)