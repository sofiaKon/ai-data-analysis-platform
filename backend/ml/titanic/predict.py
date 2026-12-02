from pathlib import Path

import joblib
import pandas as pd
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = ROOT / 'models' / 'titanic' / 'best_titanic_model.joblib'
FEATURES = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f'Titanic model not found: {MODEL_PATH}')
    return joblib.load(MODEL_PATH)


def predict_survival(pclass, sex, age, sibsp, parch, fare, embarked):
    row = pd.DataFrame([{
        'Pclass': int(pclass),
        'Sex': str(sex).lower(),
        'Age': float(age),
        'SibSp': int(sibsp),
        'Parch': int(parch),
        'Fare': float(fare),
        'Embarked': str(embarked).upper(),
    }], columns=FEATURES)
    model = load_model()
    prediction = int(model.predict(row)[0])
    probability = None
    if hasattr(model, 'predict_proba'):
        classes = list(model.classes_)
        if 1 in classes:
            probability = float(model.predict_proba(row)[0][classes.index(1)])
    return {'prediction': prediction, 'survival_probability': probability, 'model_type': type(model).__name__}
