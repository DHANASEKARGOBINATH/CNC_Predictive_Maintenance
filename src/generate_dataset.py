
import numpy as np
import pandas as pd
from pathlib import Path

# Reproducible demo data
np.random.seed(42)

n = 2000

machines = ["CNC-01", "CNC-02", "VMC-01", "HMC-01", "LATHE-01"]

df = pd.DataFrame({
    "machine_id": np.random.choice(machines, n),
    "temperature_c": np.random.normal(65, 8, n).clip(35, 100),
    "vibration_mm_s": np.random.normal(2.5, 0.8, n).clip(0.3, 7),
    "spindle_load_pct": np.random.normal(60, 15, n).clip(10, 100),
    "spindle_rpm": np.random.normal(3000, 700, n).clip(500, 6000),
    "runtime_hours": np.random.uniform(1, 24, n),
    "tool_wear_min": np.random.uniform(0, 500, n)
})

# Demo failure label based on simulated risk conditions
risk_score = (
    (df["temperature_c"] > 78).astype(int)
    + (df["vibration_mm_s"] > 3.8).astype(int)
    + (df["spindle_load_pct"] > 85).astype(int)
    + (df["tool_wear_min"] > 400).astype(int)
)

failure_probability = np.where(
    risk_score >= 2, 0.75,
    np.where(risk_score == 1, 0.15, 0.02)
)

df["failure"] = np.random.binomial(1, failure_probability)

# Save dataset
output_path = Path(__file__).resolve().parents[1] / "data" / "cnc_sensor_data.csv"
df.to_csv(output_path, index=False)

print("Dataset created successfully!")
print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nFailure distribution:")
print(df["failure"].value_counts())
print("\nSaved to:", output_path)
