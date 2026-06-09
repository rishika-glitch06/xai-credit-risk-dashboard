import pandas as pd

# Dataset load karo
df = pd.read_csv("data/german_credit_data.csv")

# Pehli 5 rows dekho
print(df.head())

# Dataset ka size dekho
print("\nShape:")
print(df.shape)

# Columns dekho
print("\nColumns:")
print(df.columns)
print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistics:")
print(df.describe())
# Missing values fill

df["Saving accounts"] = df["Saving accounts"].fillna("unknown")

df["Checking account"] = df["Checking account"].fillna("unknown")

print("\nMissing values after cleaning:")
print(df.isnull().sum())
# Categorical columns ko numbers me convert karo

df_encoded = pd.get_dummies(df, drop_first=True)

print("\nEncoded Dataset Shape:")
print(df_encoded.shape)

print("\nEncoded Columns:")
print(df_encoded.columns)
from sklearn.model_selection import train_test_split

# Features aur Target alag karo

X = df_encoded.drop("Risk_good", axis=1)
y = df_encoded["Risk_good"]

# Train Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)
from sklearn.model_selection import train_test_split

# Features and Target

X = df_encoded.drop("Risk_good", axis=1)
y = df_encoded["Risk_good"]

# Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

# Model

model = XGBClassifier(
    random_state=42,
    n_estimators=100
)

model.fit(X_train, y_train)

# Prediction

y_pred = model.predict(X_test)

# Accuracy

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

# Features and Target

X = df_encoded.drop("Risk_good", axis=1)
y = df_encoded["Risk_good"]

# Extra index column hata do

X = X.drop("Unnamed: 0", axis=1)

# Train Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

# Model

model = XGBClassifier(
    random_state=42,
    n_estimators=100
)

model.fit(X_train, y_train)

# Prediction

y_pred = model.predict(X_test)

# Accuracy

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)
import joblib

joblib.dump(model, "models/xgb_model.pkl")

print("Model Saved Successfully!")