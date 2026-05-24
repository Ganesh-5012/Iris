import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset without pandas
# Iris.csv header: Id,SepalLengthCm,SepalWidthCm,PetalLengthCm,PetalWidthCm,Species
rows = np.genfromtxt(
    "Iris.csv",
    delimiter=",",
    skip_header=1,
    dtype=None,
    encoding="utf-8",
)

# Ensure rows is iterable of tuples
rows_list = list(rows)

# Each row like: (Id, SepalLengthCm, SepalWidthCm, PetalLengthCm, PetalWidthCm, Species)
X = np.array([[r[1], r[2], r[3], r[4]] for r in rows_list], dtype=float)
y = np.array([r[5] for r in rows_list], dtype=str)

print("Dataset Preview:")
for i in range(min(5, len(X))):
    print(f"{X[i,0]:.2f}, {X[i,1]:.2f}, {X[i,2]:.2f}, {X[i,3]:.2f} -> {y[i]}")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

