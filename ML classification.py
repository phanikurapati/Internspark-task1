# ==========================================================
# SUPERVISED CLASSIFICATION PROJECT
# Breast Cancer Prediction
# ==========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    RocCurveDisplay
)

# ==========================================================
# LOAD DATASET
# ==========================================================

data = load_breast_cancer()

X = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

y = data.target

print("Dataset Shape:", X.shape)
print("\nTarget Classes:")
print(data.target_names)

# ==========================================================
# DATA PREPROCESSING
# ==========================================================

print("\nMissing Values:")
print(X.isnull().sum().sum())

# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ==========================================================
# FEATURE SCALING
# ==========================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================================
# LOGISTIC REGRESSION
# ==========================================================

lr_model = LogisticRegression(max_iter=5000)

lr_model.fit(X_train_scaled, y_train)

y_pred_lr = lr_model.predict(X_test_scaled)
y_prob_lr = lr_model.predict_proba(X_test_scaled)[:, 1]

# ==========================================================
# RANDOM FOREST
# ==========================================================

rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)
y_prob_rf = rf_model.predict_proba(X_test)[:, 1]

# ==========================================================
# EVALUATION FUNCTION
# ==========================================================

def evaluate_model(name, y_true, y_pred, y_prob):

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_prob)

    print("\n" + "="*50)
    print(name)
    print("="*50)

    print("Accuracy :", round(accuracy,4))
    print("Precision:", round(precision,4))
    print("Recall   :", round(recall,4))
    print("F1 Score :", round(f1,4))
    print("ROC-AUC  :", round(roc_auc,4))

    print("\nClassification Report")
    print(classification_report(y_true, y_pred))

    return [accuracy, precision, recall, f1, roc_auc]

# ==========================================================
# MODEL EVALUATION
# ==========================================================

lr_results = evaluate_model(
    "Logistic Regression",
    y_test,
    y_pred_lr,
    y_prob_lr
)

rf_results = evaluate_model(
    "Random Forest",
    y_test,
    y_pred_rf,
    y_prob_rf
)

# ==========================================================
# CROSS VALIDATION
# ==========================================================

print("\n" + "="*50)
print("CROSS VALIDATION")
print("="*50)

lr_cv = cross_val_score(
    lr_model,
    X_train_scaled,
    y_train,
    cv=5,
    scoring="accuracy"
)

rf_cv = cross_val_score(
    rf_model,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy"
)

print("\nLogistic Regression CV Accuracy:",
      lr_cv.mean())

print("Random Forest CV Accuracy:",
      rf_cv.mean())

# ==========================================================
# CONFUSION MATRIX
# ==========================================================

cm = confusion_matrix(y_test, y_pred_rf)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ==========================================================
# ROC CURVE
# ==========================================================

RocCurveDisplay.from_predictions(
    y_test,
    y_prob_lr
)

plt.title("ROC Curve - Logistic Regression")
plt.show()

RocCurveDisplay.from_predictions(
    y_test,
    y_prob_rf
)

plt.title("ROC Curve - Random Forest")
plt.show()

# ==========================================================
# FEATURE IMPORTANCE
# ==========================================================

importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
})

importance = importance.sort_values(
    by='Importance',
    ascending=False
)

print("\nTop 10 Important Features")
print(importance.head(10))

plt.figure(figsize=(10,6))

sns.barplot(
    data=importance.head(10),
    x='Importance',
    y='Feature'
)

plt.title("Top 10 Feature Importance")
plt.show()

# ==========================================================
# RESULTS COMPARISON
# ==========================================================

results = pd.DataFrame({
    'Metric': [
        'Accuracy',
        'Precision',
        'Recall',
        'F1 Score',
        'ROC-AUC'
    ],
    'Logistic Regression': lr_results,
    'Random Forest': rf_results
})

print("\nMODEL COMPARISON")
print(results)

# ==========================================================
# BEST MODEL
# ==========================================================

if rf_results[4] > lr_results[4]:
    print("\nBest Model: Random Forest")
else:
    print("\nBest Model: Logistic Regression")

print("\nProject Completed Successfully!")
