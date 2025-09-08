import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import numpy as np

df = pd.read_csv("car data.csv")   

# Feature engineering
df["car_age"] = 2020 - df["Year"]

# Dropping unused columns
df = df.drop(["Year", "Car_Name"], axis=1)

# Features & Labels
labels = df["Selling_Price"].copy()
features = df.drop("Selling_Price", axis=1)

# Separate numeric and categorical attributes
num_attribs = features.select_dtypes(include=[np.number]).columns.tolist()
cat_attribs = features.select_dtypes(exclude=[np.number]).columns.tolist()

# Preprocessing pipeline
num_pipeline = Pipeline([
    ("scaler", StandardScaler())
])

cat_pipeline = Pipeline([
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

full_pipeline = ColumnTransformer([
    ("num", num_pipeline, num_attribs),
    ("cat", cat_pipeline, cat_attribs)
])

features_prepared = full_pipeline.fit_transform(features)

# ----------------------------
# Models
# ----------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42, n_estimators=200)
}

# ----------------------------
# Cross-Validation RMSE
# ----------------------------
for name, model in models.items():
    rmse_scores = -cross_val_score(
        model,
        features_prepared,
        labels,
        scoring="neg_root_mean_squared_error",
        cv=10
    )
    
    print(f"\n{name} CV RMSEs:", rmse_scores)
    print(f"\nCross-Validation Performance ({name}):")
    print(pd.Series(rmse_scores).describe())
    print("-" * 50)
