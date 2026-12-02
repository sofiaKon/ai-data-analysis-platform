
from pathlib import Path

import joblib
import pandas as pd

from backend.ml.titanic.preprocessing import FEATURES

ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = ROOT / "models" / "titanic" / "best_titanic_model.joblib"
TEST_PATH = ROOT / "data" / "titanic" / "test.csv"
OUTPUT_PATH = ROOT / "reports" / "titanic" / "titanic_predictions.csv"

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

model = joblib.load(MODEL_PATH)
test_df = pd.read_csv(TEST_PATH)

X_test = test_df[FEATURES]

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

results = pd.DataFrame({
    "PassengerId": test_df["PassengerId"],
    "Survived": predictions,
    "Survival_Probability": probabilities
})

results.to_csv(OUTPUT_PATH, index=False)

print("\n=== TITANIC TEST PREDICTIONS ===")
print(results.head(20).to_string(index=False))

print(f"\nTotal predictions: {len(results)}")
print(f"Predicted survived: {(predictions == 1).sum()}")
print(f"Predicted not survived: {(predictions == 0).sum()}")
print(f"\nPredictions saved: {OUTPUT_PATH}")
