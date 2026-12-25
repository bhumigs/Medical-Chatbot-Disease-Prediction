
import pandas as pd

# Load datasets
train = pd.read_csv("dataset/Training.csv")
test = pd.read_csv("dataset/Testing.csv")

# Remove unnecessary columns
train = train.loc[:, ~train.columns.str.contains("^Unnamed")]
test = test.loc[:, ~test.columns.str.contains("^Unnamed")]

# Remove duplicates from training
train = train.drop_duplicates()

# Find overlapping records
combined = train.merge(
    test,
    how="inner",
    on=list(train.columns),
)

print("Overlapping records:", len(combined))

# Remove overlapping records from training
train_clean = train.merge(
    test.drop_duplicates(),
    how="left",
    on=list(train.columns),
    indicator=True
)

train_clean = train_clean[
    train_clean["_merge"] == "left_only"
].drop(columns="_merge")

# Save cleaned dataset
train_clean.to_csv("dataset/Training_Cleaned.csv", index=False)

print("Original unique training records:", len(train))
print("Cleaned training records:", len(train_clean))
print("Testing records:", len(test))

print("\nRemaining disease distribution:")
print(train_clean["prognosis"].value_counts())
