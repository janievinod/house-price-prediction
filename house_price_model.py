# ==============================
# House Price Prediction Project
# Dataset: California Housing
# ==============================

import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import matplotlib.pyplot as plt




# Load dataset
housing = fetch_california_housing(as_frame=True)

# Features and target
X = housing.data
y = housing.target

# Display first rows
print("Features (X):")
print(X.head())

print("\nTarget (y):")
print(y.head())
# ==============================
# Check for missing values
# ==============================

print("\nMissing values in each column:")
print(X.isnull().sum())
# ==============================
# Feature Scaling
# ==============================

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nScaled feature sample:")
print(X_scaled[:5])
# ==============================
# Train-Test Split
# ==============================

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print("\nTraining set size:", X_train.shape)
print("Testing set size:", X_test.shape)
# ==============================
# Model Evaluation
# ==============================

from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\nModel Evaluation:")
print("Mean Absolute Error (MAE):", mae)
print("Root Mean Squared Error (RMSE):", rmse)
# Visualization: Actual vs Predicted
plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("Actual vs Predicted House Prices")
plt.show()

