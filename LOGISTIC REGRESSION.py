#!/usr/bin/env python
# coding: utf-8

# In[2]:


# Breast Cancer Prediction using Logistic Regression

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load Dataset
df = pd.read_csv("Cancer_Data.csv")

# Remove empty column
df = df.dropna(axis=1)

# Drop unnecessary ID column
df.drop("id", axis=1, inplace=True)

# Encode Target Variable
le = LabelEncoder()
df["diagnosis"] = le.fit_transform(df["diagnosis"])

# Split Features and Target
X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train Logistic Regression Model
model = LogisticRegression(max_iter=200)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("=" * 50)
print("Breast Cancer Prediction using Logistic Regression")
print("=" * 50)

print(f"\nAccuracy: {accuracy:.4f}")

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Benign", "Malignant"]
))


# In[7]:


# app.py

import gradio as gr
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# =========================
# Load and Prepare Dataset
# =========================

df = pd.read_csv("Cancer_Data.csv")

# Remove empty column
df = df.dropna(axis=1)

# Remove ID column
df.drop("id", axis=1, inplace=True)

# Encode target variable
le = LabelEncoder()
df["diagnosis"] = le.fit_transform(df["diagnosis"])

# Features and target
X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]

features = list(X.columns)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Feature Scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# Logistic Regression Model
# =========================

model = LogisticRegression(max_iter=200)

model.fit(X_train_scaled, y_train)

test_accuracy = accuracy_score(
    y_test,
    model.predict(X_test_scaled)
)

# Median values for default inputs
medians = X.median()

# =========================
# Prediction Function
# =========================

def predict(*values):

    sample = pd.DataFrame([values], columns=features)

    sample_scaled = scaler.transform(sample)

    prediction = model.predict(sample_scaled)[0]
    probability = model.predict_proba(sample_scaled)[0][1]

    result = "Malignant" if prediction == 1 else "Benign"

    return f"""
Prediction: {result}

Probability of Malignant Cancer: {probability:.2%}

Model Accuracy: {test_accuracy:.2%}
"""

# =========================
# Gradio Interface
# =========================

inputs = [
    gr.Number(
        label=feature,
        value=round(float(medians[feature]), 5)
    )
    for feature in features
]

demo = gr.Interface(
    fn=predict,
    inputs=inputs,
    outputs="text",
    title="Breast Cancer Prediction using Logistic Regression",
    description="""
Enter the tumor measurements below to predict whether
the tumor is Benign or Malignant.

⚠ Educational project only. Not for medical diagnosis.
""",
)

demo.launch()

