
import pandas as pd

# Load datasets
train = pd.read_csv("dataset/Training.csv")
test = pd.read_csv("dataset/Testing.csv")

# 1. Remove unnecessary columns
train = train.loc[:, ~train.columns.str.contains("^Unnamed")]
test = test.loc[:, ~test.columns.str.contains("^Unnamed")]

# 2. Check missing values
print("Missing values in training:")
print(train.isnull().sum().sum())

print("\nMissing values in testing:")
print(test.isnull().sum().sum())

# 3. Check duplicate records
print("\nTotal duplicates:", train.duplicated().sum())

# 4. Check unique records
print("\nUnique training records:", len(train.drop_duplicates()))

# 5. Check duplicates disease-wise
print("\nUnique records per disease:")
print(train.drop_duplicates().groupby("prognosis").size())

# 6. Check dataset columns
print("\nTraining columns:", train.shape[1])
print("Testing columns:", test.shape[1])


train = pd.read_csv("dataset/Training.csv")
test = pd.read_csv("dataset/Testing.csv")

# Remove unnecessary columns
train = train.loc[:, ~train.columns.str.contains("^Unnamed")]
test = test.loc[:, ~test.columns.str.contains("^Unnamed")]

# Check testing duplicates
print("Testing duplicates:", test.duplicated().sum())

# Remove duplicates from training
train_clean = train.drop_duplicates()

# Check overlap between training and testing
train_records = set(map(tuple, train_clean.values))
test_records = set(map(tuple, test.values))

overlap = train_records.intersection(test_records)

print("Unique training records:", len(train_clean))
print("Testing records:", len(test))
print("Overlapping records:", len(overlap))

# Check disease distribution in testing
print("\nTesting disease distribution:")
print(test["prognosis"].value_counts())
