
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load dataset
BASE_DIR = Path(__file__).resolve().parents[1]
df = pd.read_csv(BASE_DIR / "data" / "cnc_sensor_data.csv")

print("DATASET SHAPE")
print(df.shape)

print("\nDATA TYPES")
print(df.dtypes)

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nSTATISTICAL SUMMARY")
print(df.describe())

print("\nFAILURE DISTRIBUTION")
print(df["failure"].value_counts())

# Create output folder
output_dir = BASE_DIR / "outputs"
output_dir.mkdir(exist_ok=True)

# 1. Failure distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="failure")
plt.title("CNC Failure Distribution")
plt.xlabel("Failure (0 = Normal, 1 = Failure)")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig(output_dir / "failure_distribution.png")
plt.show()

# 2. Sensor correlation
plt.figure(figsize=(9, 6))
sns.heatmap(
    df.select_dtypes(include="number").corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("CNC Sensor Correlation")
plt.tight_layout()
plt.savefig(output_dir / "sensor_correlation.png")
plt.show()

# 3. Temperature vs Failure
plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x="failure", y="temperature_c")
plt.title("Temperature vs Failure")
plt.tight_layout()
plt.savefig(output_dir / "temperature_vs_failure.png")
plt.show()

print("\nEDA completed successfully!")
