
"""Flask web app for Heart Attack Risk Prediction."""

import os
import pickle

import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)

# 1. Load the trained Random Forest model
with open(os.path.join(BASE_DIR, "heart_model.pkl"), "rb") as f:
    model = pickle.load(f)

# 2. Load the feature columns used during training
with open(os.path.join(BASE_DIR, "feature_columns.pkl"), "rb") as f:
    FEATURES = pickle.load(f)

# 3. Use the same threshold as model.py
THRESHOLD = 0.58


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("predict.html")

    try:
        # Collect the same features used in model.py
        values = {
            "age": int(request.form.get("age", "")),
            "hypertension": int(request.form.get("hypertension", "")),
            "diabetes": int(request.form.get("diabetes", "")),
            "cholesterol_level": int(
                request.form.get("cholesterol_level", "")
            ),
            "obesity": int(request.form.get("obesity", "")),
            "previous_heart_disease": int(
                request.form.get("previous_heart_disease", "")
            ),
            "fasting_blood_sugar": int(
                request.form.get("fasting_blood_sugar", "")
            ),
            "smoking_status_Current": (
                1 if request.form.get("smoking_status") == "Current" else 0
            ),
        }

        # Validate the submitted values
        valid_ranges = (
            1 <= values["age"] <= 120
            and values["hypertension"] in (0, 1)
            and values["diabetes"] in (0, 1)
            and values["cholesterol_level"] >= 0
            and values["obesity"] in (0, 1)
            and values["previous_heart_disease"] in (0, 1)
            and values["fasting_blood_sugar"] >= 0
            and request.form.get("smoking_status")
            in ("Never", "Past", "Current")
        )

        if not valid_ranges:
            raise ValueError("Invalid input values")

    except (ValueError, TypeError):
        return render_template(
            "predict.html",
            error="Please enter valid values in all fields.",
            inputs=request.form,
        ), 400

    # Arrange the inputs in the exact training feature order
    df = pd.DataFrame([values]).reindex(columns=FEATURES)

    # Predict the probability of class 1
    probability = float(model.predict_proba(df)[0, 1])

    # Apply the same 0.58 threshold used during model evaluation
    high_risk = probability >= THRESHOLD

    return render_template(
        "result.html",
        high_risk=high_risk,
        prediction=1 if high_risk else 0,
        probability=round(probability * 100, 1),
        threshold=58,
        inputs=request.form,
    )


if __name__ == "__main__":
    app.run(debug=True)
