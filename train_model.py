import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

print("Loading datasets...")

# ----------------------------------
# MAIN IPL DATA
# ----------------------------------

df = pd.read_csv(
    "/Users/vaidehibhuwad/Downloads/IPL (1).csv",
    low_memory=False
)

# ----------------------------------
# RIVALRY DATA
# ----------------------------------

rivalry = pd.read_csv(
    "bowler_batter_rivalry.csv"
)

# ----------------------------------
# MERGE RIVALRY FEATURES
# ----------------------------------

df = df.merge(
    rivalry,
    on=["bowler", "batter"],
    how="left"
)

# ----------------------------------
# FILL NULLS
# ----------------------------------

df["dismissals_vs_batter"] = df[
    "dismissals_vs_batter"
].fillna(0)

df["runs_vs_bowler"] = df[
    "runs_vs_bowler"
].fillna(0)

df["balls_vs_bowler"] = df[
    "balls_vs_bowler"
].fillna(0)

df["strike_rate_vs_bowler"] = df[
    "strike_rate_vs_bowler"
].fillna(0)

# ----------------------------------
# FEATURES
# ----------------------------------

features = [
    "batter",
    "bowler",
    "over",
    "team_runs",
    "team_wicket",
    "batter_runs",
    "batter_balls",

    # Rivalry Features
    "dismissals_vs_batter",
    "runs_vs_bowler",
    "balls_vs_bowler",
    "strike_rate_vs_bowler"
]

target = "bowler_wicket"

df = df[features + [target]]

df = df.dropna()

print("Dataset Shape:", df.shape)

# ----------------------------------
# LABEL ENCODING
# ----------------------------------

batter_encoder = LabelEncoder()
bowler_encoder = LabelEncoder()

df["batter"] = batter_encoder.fit_transform(df["batter"])
df["bowler"] = bowler_encoder.fit_transform(df["bowler"])

# ----------------------------------
# SPLIT
# ----------------------------------

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ----------------------------------
# MODEL
# ----------------------------------

print("Training...")

model = RandomForestClassifier(
    n_estimators=500,
    max_depth=20,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# ----------------------------------
# EVALUATION
# ----------------------------------

predictions = model.predict(X_test)

print("\nAccuracy:")
print(accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# ----------------------------------
# FEATURE IMPORTANCE
# ----------------------------------

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance)

# ----------------------------------
# SAVE
# ----------------------------------

joblib.dump(model, "wicket_model.pkl")
joblib.dump(batter_encoder, "batter_encoder.pkl")
joblib.dump(bowler_encoder, "bowler_encoder.pkl")

print("\nModel Saved Successfully!")