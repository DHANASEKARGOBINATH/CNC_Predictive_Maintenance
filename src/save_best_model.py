
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = Path(__file__).resolve().parents[1]

# Load dataset
df = pd.read_csv(BASE_DIR / "data" / "cnc_sensor_data.csv")

X = df.drop(columns=["failure", "machine_id"])
y = df["failure"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Best model from GridSearchCV
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=4,
    min_samples_split=2,
    min_samples_leaf=1,
    class_weight="balanced",
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Save model
model_path = BASE_DIR / "models" / "cnc_failure_model.pkl"

joblib.dump(model, model_path)

print("Model saved successfully!")
print("Location:", model_path)
