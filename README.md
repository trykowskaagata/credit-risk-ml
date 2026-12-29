# Credit Risk Classification & Energy Consumption Modelling

An end-to-end machine learning project: predicting **loan default** with classical models and neural networks, plus approximating **office energy consumption** with a neural network and a fuzzy logic controller.

## Part 1 – Credit risk: classical models

Binary classification on the [Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) (~32,500 loan applicants).

- **Data cleaning:** removal of implausible records, median imputation, income capping at the 99th percentile + log transform
- **Preprocessing:** one-hot encoding, stratified train/test split, MinMax scaling, **SMOTE** for class imbalance (training set only, no data leakage)
- **Exploration:** correlation analysis, PCA, t-SNE, Random Forest feature importance
- **Models:** Logistic Regression with RFECV feature selection, Logistic Regression with polynomial features, k-NN, calibrated Linear SVM

## Part 2 – Credit risk: neural networks

- Comparison of 4 `MLPClassifier` architectures (overfitting analysis, learning curves)
- Comparison of activation functions: ReLU, Tanh, Sigmoid
- Final comparison of all classifiers (accuracy, F1 per class, ROC-AUC)

| Model | Accuracy | F1 (default) | ROC-AUC |
|---|---|---|---|
| Logistic Regression + RFECV | 0.817 | 0.650 | 0.882 |
| **Logistic Regression + Poly(2)** | **0.912** | **0.767** | 0.910 |
| k-NN (k = 5) | 0.898 | 0.729 | 0.872 |
| Linear SVM (calibrated) | 0.871 | 0.649 | 0.879 |
| MLP (32, 16) | 0.896 | 0.757 | **0.915** |

## Part 3 – Energy consumption: MLP vs fuzzy logic

Hourly energy consumption of an office building, predicted from outdoor temperature, number of employees and hour of the day.

- **Data-driven approach:** `MLPRegressor` reaches **R² ≈ 0.91** on the test set
- **Knowledge-driven approach:** Mamdani fuzzy controller (scikit-fuzzy) built from IF–THEN rules, with an improved, calibrated version
- Response curves comparing the expert reference function, the MLP and the fuzzy controllers

## Tech stack

Python · pandas · NumPy · scikit-learn · imbalanced-learn · scikit-fuzzy · Matplotlib · Seaborn

## How to run

1. Download `credit_risk_dataset.csv` from Kaggle.
2. Open `Credit_Risk_and_Energy_ML.ipynb` and set `DATA_PATH` to the file location.
3. Run all cells (Part 3 generates its own data).

```bash
pip install pandas numpy scikit-learn imbalanced-learn scikit-fuzzy matplotlib seaborn
```

---
*Project for the course "Introduction to Machine Learning", University of Łódź.*
