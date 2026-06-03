import pandas as pd

df = pd.read_csv(
    "/Users/vaidehibhuwad/Downloads/IPL (1).csv",
    low_memory=False
)

# -------------------------
# DISMISSALS
# -------------------------

dismissals = (
    df[df["bowler_wicket"] == 1]
    .groupby(["bowler", "batter"])
    .size()
    .reset_index(name="dismissals_vs_batter")
)

# -------------------------
# RUNS + BALLS
# -------------------------

stats = (
    df.groupby(["bowler", "batter"])
    .agg(
        runs_vs_bowler=("batter_runs", "sum"),
        balls_vs_bowler=("ball", "count")
    )
    .reset_index()
)

# -------------------------
# MERGE
# -------------------------

rivalry = stats.merge(
    dismissals,
    on=["bowler", "batter"],
    how="left"
)

rivalry["dismissals_vs_batter"] = rivalry[
    "dismissals_vs_batter"
].fillna(0)

# -------------------------
# STRIKE RATE
# -------------------------

rivalry["strike_rate_vs_bowler"] = (
    rivalry["runs_vs_bowler"]
    / rivalry["balls_vs_bowler"]
) * 100

# -------------------------
# SAVE
# -------------------------

rivalry.to_csv(
    "bowler_batter_rivalry.csv",
    index=False
)

print(rivalry.head())

print("\nSaved Successfully!")
print("bowler_batter_rivalry.csv")