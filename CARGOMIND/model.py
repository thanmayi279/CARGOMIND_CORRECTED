"""
CARGOMIND - Random Forest Freight Demand Model
Trains, evaluates and saves a Random Forest Regression model.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import warnings
warnings.filterwarnings("ignore")

from dataset import save_dataset

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "freight_rf_model.joblib"
ENCODERS_PATH = MODEL_DIR / "label_encoders.joblib"
METRICS_PATH = MODEL_DIR / "metrics.joblib"
FEATURE_COLS = [
    "distance_km", "weight_tons", "fuel_price",
    "weather_encoded", "traffic_encoded",
    "origin_encoded", "destination_encoded"
]


def prepare_features(df: pd.DataFrame, fit_encoders: bool = True, encoders: dict = None):
    """Encode categorical features."""
    df = df.copy()

    if fit_encoders:
        encoders = {
            "weather": LabelEncoder(),
            "traffic": LabelEncoder(),
            "origin": LabelEncoder(),
            "destination": LabelEncoder()
        }
        df["weather_encoded"] = encoders["weather"].fit_transform(df["weather"])
        df["traffic_encoded"] = encoders["traffic"].fit_transform(df["traffic"])
        df["origin_encoded"] = encoders["origin"].fit_transform(df["origin"])
        df["destination_encoded"] = encoders["destination"].fit_transform(df["destination"])
    else:
        # Handle unseen labels safely
        for col, le in encoders.items():
            known = set(le.classes_)
            df[f"{col}_encoded"] = df[col].apply(
                lambda x: le.transform([x])[0] if x in known else -1
            )

    return df, encoders


def train_model(data_path: str = "freight_data.csv"):
    """Train Random Forest model and save artifacts."""

    MODEL_DIR.mkdir(exist_ok=True)

    # Load or generate data
    if not Path(data_path).exists():
        print("Dataset not found. Generating synthetic data...")
        save_dataset(data_path)

    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} records.")

    # Prepare features
    df_encoded, encoders = prepare_features(df, fit_encoders=True)

    X = df_encoded[FEATURE_COLS]
    y = df_encoded["freight_demand"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train Random Forest
    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    print("Training Random Forest Regressor...")
    model.fit(X_train, y_train)

    # Predictions & Metrics
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    metrics = {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "n_train": len(X_train),
        "n_test": len(X_test)
    }

    print("\n===== Model Performance =====")
    print(f"MAE  : {metrics['mae']}")
    print(f"MSE  : {metrics['mse']}")
    print(f"RMSE : {metrics['rmse']}")
    print(f"R²   : {metrics['r2']}")

    # Save artifacts
    joblib.dump(model, MODEL_PATH)
    joblib.dump(encoders, ENCODERS_PATH)
    joblib.dump(metrics, METRICS_PATH)

    # Also save test predictions for visualization
    test_results = pd.DataFrame({
        "actual": y_test.values,
        "predicted": y_pred
    })
    test_results.to_csv(MODEL_DIR / "test_predictions.csv", index=False)

    print(f"\n✅ Model saved to {MODEL_PATH}")
    return model, encoders, metrics


def load_model():
    """Load trained model and encoders."""
    if not MODEL_PATH.exists():
        print("Model not found. Training new model...")
        return train_model()

    model = joblib.load(MODEL_PATH)
    encoders = joblib.load(ENCODERS_PATH)
    metrics = joblib.load(METRICS_PATH)
    return model, encoders, metrics


def predict_demand(
    origin: str,
    destination: str,
    distance_km: float,
    weight_tons: float,
    fuel_price: float,
    weather: str,
    traffic: str
) -> float:
    """Predict freight demand for a single shipment."""

    model, encoders, _ = load_model()

    input_df = pd.DataFrame([{
        "origin": origin,
        "destination": destination,
        "distance_km": distance_km,
        "weight_tons": weight_tons,
        "fuel_price": fuel_price,
        "weather": weather,
        "traffic": traffic
    }])

    input_encoded, _ = prepare_features(input_df, fit_encoders=False, encoders=encoders)
    X = input_encoded[FEATURE_COLS]

    prediction = model.predict(X)[0]
    return round(float(prediction), 2)


if __name__ == "__main__":
    train_model()
