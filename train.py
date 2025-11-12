# train.py
import warnings
warnings.filterwarnings("ignore")

import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# Try to import XGBoost and CatBoost; if not available we'll fall back later
try:
    from xgboost import XGBRegressor
    xgb_available = True
except Exception:
    xgb_available = False

try:
    from catboost import CatBoostRegressor
    cat_available = True
except Exception:
    cat_available = False

RANDOM_STATE = 42
DATA_PATH = "data.csv"   # put your dataset filename here
TARGET = "price"         # change if your target column name differs

def load_data(path):
    df = pd.read_csv(path)
    return df

def feature_engineering(df):
    # 1) Basic magic features
    # Use lat/long if present
    if "lat" in df.columns and "long" in df.columns:
        # keep lat/long as-is
        pass
    else:
        # if not available, keep city/statezip for encoding later
        print("lat/long not found; will encode city/statezip as categoricals.")

    # Create total_sqft
    if {"sqft_above", "sqft_basement"}.issubset(df.columns):
        df["total_sqft"] = df["sqft_above"].fillna(0) + df["sqft_basement"].fillna(0)
    elif "sqft_living" in df.columns:
        df["total_sqft"] = df["sqft_living"].fillna(df["sqft_living"].median())
    else:
        df["total_sqft"] = df.get("sqft_living", df.select_dtypes(include=[np.number]).iloc[:,0])

    # House age
    current_year = 2025
    if "yr_built" in df.columns:
        df["house_age"] = current_year - df["yr_built"].fillna(current_year)
    else:
        df["house_age"] = 0

    # Renovation age: 0 if not renovated
    if "yr_renovated" in df.columns:
        df["renovation_age"] = np.where(df["yr_renovated"]>0, current_year - df["yr_renovated"], 0)
    else:
        df["renovation_age"] = 0

    # Price per sqft (for EDA; don't use as predictor to avoid leakage)
    if TARGET in df.columns and "total_sqft" in df.columns:
        df["price_per_sqft"] = df[TARGET] / (df["total_sqft"].replace(0, np.nan))
        df["price_per_sqft"].fillna(df["price_per_sqft"].median(), inplace=True)

    # Fill NAs for numeric columns with median
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # Fill categorical NAs
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    df[cat_cols] = df[cat_cols].fillna("unknown")

    return df

def remove_outliers(df):
    # Remove extremely high priced houses or giant sqft that distort training
    if TARGET in df.columns:
        q_hi = df[TARGET].quantile(0.995)   # drop top 0.5%
        df = df[df[TARGET] <= q_hi]
    # Also remove absurdly large houses
    if "total_sqft" in df.columns:
        df = df[df["total_sqft"] <= 10000]  # tune threshold as needed
    return df

def build_preprocessor(df):
    # Choose features to use (numeric & categorical)
    numeric_features = []
    categorical_features = []

    # pick numeric candidates
    for c in ["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
              "waterfront", "view", "condition", "sqft_above", "sqft_basement",
              "total_sqft", "house_age", "renovation_age", "lat", "long"]:
        if c in df.columns:
            numeric_features.append(c)

    # pick categoricals (if lat/long not present, city/statezip will be used)
    for c in ["city", "statezip"]:
        if c in df.columns:
            categorical_features.append(c)

    # ColumnTransformer
    numeric_transformer = Pipeline([
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ],
        remainder="drop"
    )

    used_features = numeric_features + categorical_features
    print("Using numeric features:", numeric_features)
    print("Using categorical features:", categorical_features)
    return preprocessor, used_features

def train_and_compare(X, y, preprocessor):
    # Prepare candidate models
    candidates = {}

    if xgb_available:
        candidates["xgb"] = XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, objective="reg:squarederror")
    if cat_available:
        candidates["cat"] = CatBoostRegressor(random_state=RANDOM_STATE, verbose=0)
    # fallback options
    candidates["rf"] = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    candidates["gbr"] = GradientBoostingRegressor(random_state=RANDOM_STATE)

    results = {}
    for name, model in candidates.items():
        print(f"\nTraining candidate: {name}")
        pipe = Pipeline([("pre", preprocessor), ("model", model)])
        # quick CV score for baseline
        cv_scores = cross_val_score(pipe, X, y, cv=5, scoring="r2", n_jobs=-1)
        print(f"{name} CV R2 mean: {cv_scores.mean():.4f} | std: {cv_scores.std():.4f}")
        # Fit on full training for final eval
        pipe.fit(X, y)
        results[name] = pipe

    return results

from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

def evaluate_model(pipe, X_test, y_test):
    preds = pipe.predict(X_test)
    r2 = r2_score(y_test, preds)

    mse = mean_squared_error(y_test, preds)
    rmse = mse ** 0.5

    mae = mean_absolute_error(y_test, preds)

    return {
        "r2": r2,
        "rmse": rmse,
        "mae": mae
    }

def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Place your dataset as '{DATA_PATH}' in project folder.")

    df = load_data(DATA_PATH)
    print("Loaded data:", df.shape)

    df = feature_engineering(df)
    print("After feature engineering:", df.shape)

    df = remove_outliers(df)
    print("After outlier removal:", df.shape)

    # Ensure target exists
    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' not found in data. Update TARGET variable in script.")

    # Build preprocessor based on available columns
    preprocessor, used_features = build_preprocessor(df)

    X = df[used_features]
    y = df[TARGET]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=RANDOM_STATE)
    print("Train/Test shapes:", X_train.shape, X_test.shape)

    # Train candidate models quickly and compare
    candidates = train_and_compare(X_train, y_train, preprocessor)

    # Evaluate all candidates on test set
    evals = {}
    for name, pipe in candidates.items():
        metrics = evaluate_model(pipe, X_test, y_test)
        print(f"\n{name} test metrics: R2={metrics['r2']:.4f}  RMSE={metrics['rmse']:.2f}  MAE={metrics['mae']:.2f}")
        evals[name] = metrics

    # Choose best by R2
    best_name = max(evals, key=lambda n: evals[n]["r2"])
    print("\nBest model on test by R2:", best_name)

    best_pipe = candidates[best_name]

    # Save best pipeline
    joblib.dump(best_pipe, "house_price_model.joblib")
    print("Saved best model pipeline to house_price_model.joblib")

if __name__ == "__main__":
    main()
