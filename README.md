# LOGISTIC REGRESSION

## Overview

This project implements a Logistic Regression model to classify breast cancer tumors as Benign (B) or Malignant (M) using the Breast Cancer Wisconsin Dataset. The goal is to assist in early cancer detection through predictive analytics and supervised machine learning. The project includes data preprocessing, exploratory data analysis (EDA), feature scaling, model training, evaluation, and a Gradio-based prediction interface.

## Dataset

The dataset contains 569 patient records and 30 diagnostic features related to cell nuclei characteristics computed from breast mass images. The target variable is:

0 → Benign
1 → Malignant

After preprocessing, the dataset contains 30 predictive features and 1 target variable.

## Project Workflow

1.Data Cleaning and Preprocessing
2.Handling Missing Values
3.Label Encoding of Diagnosis Labels
4.Exploratory Data Analysis (EDA)
5.Feature Scaling using StandardScaler
6.Train-Test Split (80:20)
7.Logistic Regression Model Training
8.Model Evaluation
9.Breast Cancer Prediction using Gradio Interface

## Exploratory Data Analysis

The project includes correlation analysis and visualizations to understand relationships among tumor features and their impact on diagnosis.

Model Performance
Logistic Regression Results
Metric	Value
Training Accuracy	98.68%
Testing Accuracy	97.37%
Precision	97%-98%
Recall	95%-99%
F1-Score	96%-98%

The model achieved strong predictive performance on unseen test data, demonstrating excellent generalization capability.

## Confusion Matrix


[[70 1]
[ 2 41]]

This indicates that the model correctly classified the majority of benign and malignant cases with very few misclassifications.

## Technologies Used

Python
Pandas
NumPy
Scikit-Learn
Matplotlib
Seaborn
Gradio
