# Breast Cancer Prediction Using Machine Learning

## Project Overview

This project builds and evaluates supervised machine learning models to predict whether a breast tumor is **malignant** or **benign** using the Breast Cancer Wisconsin dataset from Scikit-Learn.

The project demonstrates the complete machine learning workflow, including data preprocessing, train-test splitting, cross-validation, model training, evaluation, and comparison.

---

## Objective

Develop and evaluate classification models capable of accurately predicting breast cancer diagnoses.

---

## Dataset

**Dataset:** Breast Cancer Wisconsin Dataset

**Source:** Scikit-Learn Built-in Dataset

**Features:** 30 numerical features describing tumor characteristics.

**Target Classes:**

* 0 = Malignant
* 1 = Benign

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn
* Google Colab

---

## Machine Learning Models

### 1. Logistic Regression

A linear classification algorithm used as a baseline model.

### 2. Random Forest Classifier

An ensemble learning algorithm that combines multiple decision trees for improved performance.

---

## Project Workflow

1. Load dataset from Scikit-Learn.
2. Perform data inspection and preprocessing.
3. Split data into training and testing sets.
4. Scale features using StandardScaler.
5. Train Logistic Regression model.
6. Train Random Forest model.
7. Perform 5-fold Cross Validation.
8. Evaluate models using:

   * Accuracy
   * Precision
   * Recall
   * F1-Score
   * ROC-AUC
9. Visualize results using:

   * Confusion Matrix
   * ROC Curve
   * Feature Importance Plot
10. Compare model performance and select the best model.

---

## Evaluation Metrics

The following metrics are used:

* Accuracy
* Precision
* Recall
* F1-Score
* ROC-AUC Score

---

## Results

Both models achieved excellent classification performance.

Random Forest generally achieved the best overall performance with higher ROC-AUC and classification accuracy.

---

## Visualizations

The notebook includes:

* Confusion Matrix
* ROC Curve
* Feature Importance Chart
* Model Comparison Table

---

## How to Run

### Google Colab

1. Open Google Colab.
2. Create a new notebook.
3. Copy and paste the Python code.
4. Run all cells.

### Local Machine

Install required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

Run:

```bash
python project.py
```

---

## Project Structure

```text
Breast-Cancer-Prediction/
│
├── Breast_Cancer_Prediction.ipynb
├── README.md
└── requirements.txt
```

---

## Conclusion

This project successfully demonstrates supervised classification using Logistic Regression and Random Forest algorithms. After evaluating multiple performance metrics and cross-validation scores, Random Forest was selected as the best-performing model for breast cancer prediction.
