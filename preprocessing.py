
import pandas as pd
from sklearn.model_selection import train_test_split

# Load training dataset
df = pd.read_csv("dataset/Training.csv")

# Remove unnecessary columns
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

# Remove duplicate records
df = df.drop_duplicates()

print("Dataset shape after cleaning:", df.shape)

# Separate features and target
X = df.drop("prognosis", axis=1)
y = df["prognosis"]

print("Features shape:", X.shape)
print("Target shape:", y.shape)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

print("\nTraining disease distribution:")
print(y_train.value_counts())

print("\nTesting disease distribution:")
print(y_test.value_counts())
