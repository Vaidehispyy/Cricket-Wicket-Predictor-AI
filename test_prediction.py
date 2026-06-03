import joblib
import pandas as pd

model = joblib.load("wicket_model.pkl")
batter_encoder = joblib.load("batter_encoder.pkl")
bowler_encoder = joblib.load("bowler_encoder.pkl")

batter = "V Kohli"
bowler = "JJ Bumrah"

sample = pd.DataFrame({
    "batter": [batter_encoder.transform([batter])[0]],
    "bowler": [bowler_encoder.transform([bowler])[0]],
    "over": [18],
    "team_runs": [160],
    "team_wicket": [4],
    "batter_runs": [65],
    "batter_balls": [42]
})

probability = model.predict_proba(sample)[0][1]

print("\n==============================")
print("WICKET PREDICTION")
print("==============================")

print(f"Batter : {batter}")
print(f"Bowler : {bowler}")

print(f"\nWicket Probability : {probability*100:.2f}%")

if probability > 0.5:
    print("Prediction : WICKET")
else:
    print("Prediction : NO WICKET")