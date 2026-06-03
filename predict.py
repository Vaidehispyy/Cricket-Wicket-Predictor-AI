import joblib
import pandas as pd

model = joblib.load("wicket_model.pkl")
batter_encoder = joblib.load("batter_encoder.pkl")
bowler_encoder = joblib.load("bowler_encoder.pkl")

batter = "V Kohli"
bowler = "JJ Bumrah"

data = pd.DataFrame({
    "batter": [batter_encoder.transform([batter])[0]],
    "bowler": [bowler_encoder.transform([bowler])[0]],
    "over": [18],
    "team_runs": [150],
    "team_wicket": [4],
    "batter_runs": [55],
    "batter_balls": [38]
})

prediction = model.predict(data)[0]
probability = model.predict_proba(data)[0][1]

print("\nPrediction:")
print("Wicket" if prediction == 1 else "No Wicket")

print(f"Wicket Probability: {probability*100:.2f}%")
