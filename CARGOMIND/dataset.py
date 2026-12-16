"""
CARGOMIND - Synthetic Freight Dataset Generator
Generates realistic synthetic shipment data for educational purposes.
All data is synthetic and clearly labeled as such.
"""

import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)

# Indian logistics hubs + major corridors
ORIGINS = [
    "Mumbai", "Delhi", "Bangalore", "Chennai", "Kolkata",
    "Hyderabad", "Pune", "Ahmedabad", "Jaipur", "Lucknow",
    "Coimbatore", "Indore", "Nagpur", "Surat", "Visakhapatnam"
]

DESTINATIONS = [
    "Delhi", "Mumbai", "Bangalore", "Hyderabad", "Chennai",
    "Kolkata", "Pune", "Ahmedabad", "Jaipur", "Lucknow",
    "Kanpur", "Patna", "Bhopal", "Chandigarh", "Kochi"
]

WEATHER_CONDITIONS = ["Clear", "Rainy", "Foggy", "Stormy", "Cloudy"]
TRAFFIC_LEVELS = ["Low", "Medium", "High", "Severe"]


def generate_synthetic_freight_data(n_samples: int = 1500) -> pd.DataFrame:
    """Generate synthetic freight shipment dataset."""

    data = []

    for _ in range(n_samples):
        origin = np.random.choice(ORIGINS)
        destination = np.random.choice([d for d in DESTINATIONS if d != origin])

        # Realistic distance ranges (km) based on Indian geography
        base_distance = np.random.randint(150, 2200)
        distance = int(base_distance + np.random.normal(0, 80))
        distance = max(80, distance)

        # Shipment weight in tons
        weight = round(np.random.uniform(0.5, 28.0), 2)

        # Fuel price (₹/litre) – realistic range
        fuel_price = round(np.random.uniform(88.0, 112.0), 2)

        weather = np.random.choice(WEATHER_CONDITIONS, p=[0.45, 0.25, 0.12, 0.08, 0.10])
        traffic = np.random.choice(TRAFFIC_LEVELS, p=[0.30, 0.40, 0.22, 0.08])

        # --- Synthetic demand generation logic (realistic relationships) ---
        # Base demand
        demand = 40 + (distance * 0.035) + (weight * 2.8)

        # Fuel impact
        demand += (fuel_price - 95) * 0.9

        # Weather impact
        weather_factor = {
            "Clear": 0, "Cloudy": 3, "Rainy": 12, "Foggy": 18, "Stormy": 28
        }
        demand += weather_factor[weather]

        # Traffic impact
        traffic_factor = {"Low": -5, "Medium": 4, "High": 15, "Severe": 28}
        demand += traffic_factor[traffic]

        # Add noise
        demand += np.random.normal(0, 8)
        demand = max(15.0, round(demand, 2))

        data.append({
            "shipment_id": f"SHP{np.random.randint(100000, 999999)}",
            "origin": origin,
            "destination": destination,
            "distance_km": distance,
            "weight_tons": weight,
            "fuel_price": fuel_price,
            "weather": weather,
            "traffic": traffic,
            "freight_demand": demand
        })

    df = pd.DataFrame(data)
    return df


def save_dataset(filepath: str = "freight_data.csv", n_samples: int = 1500):
    """Generate and save the synthetic dataset."""
    df = generate_synthetic_freight_data(n_samples)
    df.to_csv(filepath, index=False)
    print(f"✅ Synthetic dataset generated: {filepath}")
    print(f"   Records: {len(df)}")
    print(f"   Columns: {list(df.columns)}")
    print("   NOTE: This is 100% synthetic data generated for educational purposes.")
    return df


if __name__ == "__main__":
    save_dataset()
