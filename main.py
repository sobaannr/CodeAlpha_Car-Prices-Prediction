import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor


MODEL_FILE = "car_price_model.pkl"
PIPELINE_FILE = "car_price_pipeline.pkl"

def build_pipeline(num_attribs, cat_attribs):
    # Numerical pipeline
    num_pipeline = Pipeline([
        ("scaler", StandardScaler())
    ])

    # Categorical pipeline (One-Hot Encoding)
    cat_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Full pipeline
    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attribs),
        ("cat", cat_pipeline, cat_attribs)
    ])

    return full_pipeline


if not os.path.exists(MODEL_FILE):
    # =========================
    # TRAINING PHASE
    # =========================
    df = pd.read_csv("car data.csv")

    # ----- Feature Engineering -----
    # Convert Year into car age (assuming dataset Year is till 2020)
    df["car_age"] = 2020 - df["Year"]

    # Drop Car_Name (too messy and has no real use)
    df = df.drop(["Year", "Car_Name"], axis=1)

    # ----- Features & Labels -----
    labels = df["Selling_Price"].copy()
    features = df.drop("Selling_Price", axis=1)

    # Separate numeric and categorical columns
    num_attribs = features.select_dtypes(include=[np.number]).columns.tolist()
    cat_attribs = features.select_dtypes(exclude=[np.number]).columns.tolist()

    # ----- Pipeline -----
    pipeline = build_pipeline(num_attribs, cat_attribs)

    features_prepared = pipeline.fit_transform(features)

    # ----- Train Model -----
    model = RandomForestRegressor(random_state=42, n_estimators=200)
    model.fit(features_prepared, labels)

    # Save model and pipeline
    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)

    print("Car Price Prediction model (with categorical features) trained and saved.")

else:
    # =========================
    # INFERENCE PHASE
    # =========================
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

    # Load new input data
    input_data = pd.read_csv("input.csv")

    # Feature Engineering (same as training)
    input_data["car_age"] = 2020 - input_data["Year"]
    input_data = input_data.drop(["Year", "Car_Name"], axis=1)

    # Transform & Predict
    transformed_input = pipeline.transform(input_data.drop("Selling_Price", axis=1, errors="ignore"))
    predictions = model.predict(transformed_input)

    # Save predictions
    input_data["predicted_Selling_Price"] = predictions
    input_data.to_csv("output.csv", index=False)

    print("Inference complete. Results saved to output.csv")
