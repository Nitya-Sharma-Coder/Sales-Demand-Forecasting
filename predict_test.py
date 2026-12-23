
import pandas as pd
import numpy as np
import joblib


rf_model = joblib.load("model/random_forest.pkl")
preprocessor = joblib.load("model/preprocessor.pkl")

# print("Model and preprocessor loaded successfully!")

test = pd.read_csv("test.csv")
store = pd.read_csv("store.csv")
sample = pd.read_csv("sample_submission.csv")

test_df = pd.merge(test, store, on="Store", how="left")

# print("Test data shape:", test_df.shape)
# print(test_df.info())
# print(test_df.isnull().sum())

test_df["Date"] = pd.to_datetime(test_df["Date"])

test_df["Year"] = test_df["Date"].dt.year
test_df["Month"] = test_df["Date"].dt.month
test_df["Day"] = test_df["Date"].dt.day

test_df["WeekOfYear"] = (
    test_df["Date"].dt.isocalendar().week.astype(int)
)

test_df["IsWeekend"] = (
    test_df["DayOfWeek"].isin([6, 7]).astype(int)
)

def get_season(month):
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Spring"
    elif month in [6, 7, 8]:
        return "Summer"
    else:
        return "Autumn"

test_df["Season"] = test_df["Month"].apply(get_season)

# print(test_df.info())
# print(test_df.isnull().sum())

# Get original training feature columns

# Create missing value indicator columns

test_df["CompetitionDistance_Missing"] = (
    test_df["CompetitionDistance"].isnull().astype(int)
)

test_df["CompetitionMonth_Missing"] = (
    test_df["CompetitionOpenSinceMonth"].isnull().astype(int)
)

test_df["CompetitionYear_Missing"] = (
    test_df["CompetitionOpenSinceYear"].isnull().astype(int)
)

feature_columns = list(preprocessor.feature_names_in_)

test_ids = test_df["Id"].copy()

test_X = test_df[feature_columns].copy()

# Convert Store to string only if it was
# treated as categorical during training
categorical_cols = next(
    cols for name, transformer, cols in preprocessor.transformers_
    if name == "cat"
)

if "Store" in categorical_cols:
    test_X["Store"] = test_X["Store"].astype(str)

# Convert CompetitionDistance to numeric
if "CompetitionDistance" in test_X.columns:
    test_X["CompetitionDistance"] = pd.to_numeric(
        test_X["CompetitionDistance"],
        errors="coerce"
    )


test_processed = preprocessor.transform(test_X)

print("Test data preprocessing completed!")



test_predictions = rf_model.predict(test_processed)

# Closed stores have zero sales
if "Open" in test_df.columns:
    test_predictions[test_df["Open"].fillna(1).to_numpy() == 0] = 0

print("Sales prediction completed!")
print(test_predictions[:10])

# --------------------------------
# 7. Create submission file
# --------------------------------

submission = sample.copy()

submission["Sales"] = test_predictions

submission.to_csv("submission.csv", index=False)

print("Submission file created successfully!")
print(submission.head())
