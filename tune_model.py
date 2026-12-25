
import pandas as pd
import pickle

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

# 1. Load cleaned training dataset
data = pd.read_csv("dataset/Training_Cleaned.csv")

X = data.drop("prognosis", axis=1)
y = data["prognosis"]

# 2. Define cross-validation
cv = StratifiedKFold(
    n_splits=4,
    shuffle=True,
    random_state=42
)

# 3. Create Random Forest model
rf = RandomForestClassifier(
    random_state=42,
    class_weight="balanced"
)

# 4. Define parameters to test
param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

# 5. Apply Grid Search
grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=cv,
    scoring="f1_macro",
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X, y)

# 6. Display best results
print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest Cross-Validation F1 Score:")
print(grid_search.best_score_)

# 7. Save the tuned model
best_model = grid_search.best_estimator_

with open("model.pkl", "wb") as file:
    pickle.dump(best_model, file)

print("\nTuned Random Forest model saved as model.pkl")
