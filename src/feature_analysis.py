
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
df = pd.read_csv(BASE_DIR / "data" / "cnc_sensor_data.csv")

features = [
    "temperature_c",
    "vibration_mm_s",
    "spindle_load_pct",
    "spindle_rpm",
    "runtime_hours",
    "tool_wear_min"
]

print("\nNORMAL MACHINE AVERAGE")
print(df[df["failure"] == 0][features].mean().round(2))

print("\nFAILURE MACHINE AVERAGE")
print(df[df["failure"] == 1][features].mean().round(2))

print("\nCORRELATION WITH FAILURE")
print(
    df[features + ["failure"]]
    .corr()["failure"]
    .drop("failure")
    .sort_values(ascending=False)
    .round(3)
)
