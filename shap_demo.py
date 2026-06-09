import pandas as pd
import joblib
import shap

# Load data
df = pd.read_csv("data/german_credit_data.csv")

df["Saving accounts"] = df["Saving accounts"].fillna("unknown")
df["Checking account"] = df["Checking account"].fillna("unknown")

df_encoded = pd.get_dummies(df, drop_first=True)

X = df_encoded.drop("Risk_good", axis=1)
X = X.drop("Unnamed: 0", axis=1)

# Load model
model = joblib.load("models/xgb_model.pkl")

# SHAP
explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X)

print("SHAP Loaded Successfully")
print(shap_values.shape)