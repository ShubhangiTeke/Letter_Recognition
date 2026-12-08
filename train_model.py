
import csv
import os
import joblib

from collections import Counter
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

CSV_FILE = "gesture_data.csv"
MODEL_FILE = "letter_model.pkl"

if not os.path.exists(CSV_FILE):
    raise FileNotFoundError(
        "gesture_data.csv not found. Run collect_data.py first."
    )

X = []
y = []

with open(CSV_FILE, newline="") as file:
    reader = csv.DictReader(file)

    if not reader.fieldnames or "label" not in reader.fieldnames:
        raise ValueError("CSV must contain a label column.")

    feature_names = [
        name for name in reader.fieldnames if name != "label"
    ]

    for row in reader:
        label = row["label"].strip().upper()

        try:
            features = [float(row[name]) for name in feature_names]
        except (ValueError, TypeError):
            continue

        if label and len(features) == 63:
            X.append(features)
            y.append(label)

if not X:
    raise ValueError(
        "No valid training data. Collect samples first."
    )

counts = Counter(y)

print("\nSamples per letter:")
for letter, count in sorted(counts.items()):
    print(f"{letter}: {count}")

if len(counts) < 2:
    raise ValueError(
        "Collect at least two different letters before training."
    )

if min(counts.values()) < 2:
    raise ValueError(
        "Each letter needs at least two samples for evaluation."
    )

if min(counts.values()) < 30:
    print(
        "\nWARNING: Some letters have fewer than 30 samples. "
        "Collect more samples for better results."
    )

# Split data so we can test on unseen examples.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\nTraining model...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nTest accuracy:", round(
    accuracy_score(y_test, predictions) * 100, 2
), "%")

print("\nClassification report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

joblib.dump(
    {
        "model": model,
        "feature_names": feature_names
    },
    MODEL_FILE
)

print("\nModel saved as:", MODEL_FILE)
