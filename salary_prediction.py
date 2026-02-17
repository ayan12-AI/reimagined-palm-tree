# SALARY PREDICTION USING ANN TENSORFLOW
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import pandas as pd
import numpy as np

# -----------------------------------
# 1. CSV CLEANING
# -----------------------------------
print("\nLoading and cleaning CSV...")

df = pd.read_csv("salary_data.csv")

# Remove duplicates
df.drop_duplicates(inplace=True)

# Remove missing values
df.dropna(inplace=True)

# Convert datatypes
df["age"] = df["age"].astype(float)
df["education"] = df["education"].astype(float)
df["experience"] = df["experience"].astype(float)
df["salary"] = df["salary"].astype(float)

df.reset_index(drop=True, inplace=True)

print("CSV cleaned successfully!\n")

# -----------------------------------
# 2. PREPARE DATA
# -----------------------------------
X = df[["age", "education", "experience"]].values
y = df["salary"].values

# -----------------------------------
# 3. BUILD ANN MODEL
# -----------------------------------
model = Sequential([
    Dense(16, activation='relu', input_shape=[3]),
    Dense(8, activation='relu'),
    Dense(1)
])

model.compile(optimizer='adam', loss='mean_squared_error')

# -----------------------------------
# 4. TRAIN MODEL
# -----------------------------------
print("Training ANN model, please wait...\n")
model.fit(X, y, epochs=500, verbose=0)
print("Training complete!\n")

# -----------------------------------
# 5. USER INPUT (CLI)
# -----------------------------------
print("=== Salary Prediction System ===")

print("\nEducation Level Guide:")
print("1 = Matric")
print("2 = Intermediate")
print("3 = Bachelor")
print("4 = Master\n")

age = float(input("Enter Age: "))
education = float(input("Enter Education Level (1-4): "))
experience = float(input("Enter Years of Experience: "))

# Convert to numpy array
user_input = np.array([[age, education, experience]])

# Predict
predicted_salary = model.predict(user_input)
print(f"\nPredicted Salary: {predicted_salary[0][0]:.2f} PKR\n")