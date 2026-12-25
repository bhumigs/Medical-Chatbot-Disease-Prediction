
import pandas as pd
import pickle

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load testing dataset
data = pd.read_csv("dataset/Testing.csv")

X_test = data.drop("prognosis", axis=1)
y_test = data["prognosis"]

# 2. Load tuned model
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

# 3. Make predictions
y_pred = model.predict(X_test)

# 4. Evaluate model
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
