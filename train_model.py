import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
import joblib

# Load dataset
df = pd.read_csv("Admission_Predict.csv")
df.drop(columns=["Serial No."], inplace=True)

# Features and target
X = df.drop("Chance of Admit ", axis=1)
y = df["Chance of Admit "]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train model
model = SVR()
model.fit(X_scaled, y)

# Save model and scaler
joblib.dump(model, "svm_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("✅ Model and scaler saved.")
