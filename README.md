# Blood-Donation-Prediction

## Datasets
Due to GitHub's file size limits, both dataset files (`Warm_Up_Predict_Blood_Donations_-_Traning_Data.csv` and `Warm_Up_Predict_Blood_Donations_-_Traning_Data.xlsx`) are hosted in GitHub Releases:
* [Download All Datasets (GitHub Releases)](https://github.com/hari-hp07/Blood-Donation-Prediction/releases/tag/DATASETS)
*

This repository contains a comprehensive machine learning project designed to predict blood donation behaviors using historical donor data (recency, frequency, and tenure). 

## 📋 Table of Contents
- [Project Overview](#project-overview)
- [Dataset Description & Insights](#dataset-description--insights)
- [Robust ML Pipeline Architecture](#robust-ml-pipeline-architecture)
- [Model Evaluation & Threshold Optimization](#model-evaluation--threshold-optimization)
- [Business Interpretation](#business-interpretation)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)

---

## 🔍 Project Overview
Blood shortages are a critical bottleneck in modern healthcare. The main goal of this project is to build an end-to-end, leakage-free predictive model to determine whether a donor will make a donation in a target period (March 2007). 

To ensure scientific and engineering rigor, this project employs rigorous preprocessing, hyperparameter tuning, and decision threshold calibration designed to optimize real-world clinical metrics.

## 📊 Dataset Description & Insights
The dataset represents a classic RFM (Recency, Frequency, Monetary) marketing framework applied to blood donors:
*   **Months since Last Donation** (Recency)
*   **Number of Donations** (Frequency)
*   **Total Volume Donated (c.c.)** (Monetary equivalent)
*   **Months since First Donation** (Tenure)
*   **Made Donation in March 2007** (Target class: `1` for donor, `0` for non-donor)

### Key Exploratory Findings
1.  **Class Imbalance**: The dataset is heavily imbalanced (~76% non-donors vs. ~24% donors).
2.  **Perfect Collinearity**: `Total Volume Donated (c.c.)` was found to be perfectly correlated ($r = 1.0$) with `Number of Donations` because every donation is consistently assumed to be exactly 250 c.c. 
3.  **Recency Effect**: Donors who made a donation in March 2007 had a much lower mean recency (**5.64 months**) compared to non-donors (**10.64 months**).

## 🛠️ Robust ML Pipeline Architecture
To guarantee reproducibility and zero data leakage during evaluation, a cohesive Scikit-learn pipeline structure was implemented:
1.  **Collinearity Pruning**: Dropped `Total Volume Donated (c.c.)` to eliminate perfect collinearity and stabilize linear coefficients.
2.  **Standardization**: Implemented standard scaling (`StandardScaler`) integrated within validation folds.
3.  **Imbalance Mitigation**: Integrated class weights (`class_weight='balanced'`) and XGBoost's `scale_pos_weight` ratio explicitly into model training.
4.  **Nested & Stratified Cross-Validation**: Utilized stratified 5-fold cross-validation during `GridSearchCV` on the training set to prevent leakage.

## 📈 Model Evaluation & Threshold Optimization

### Stratified Cross-Validation Results (ROC-AUC)
*   **Support Vector Machine (SVM)**: `0.7626` (Best params: `C: 0.1`, `gamma: 0.1`)
*   **Logistic Regression**: `0.7596` (Best params: `C: 0.1`)
*   **Random Forest**: `0.7475` (Best params: `max_depth: 6`, `min_samples_leaf: 6`, `n_estimators: 100`)
*   **XGBoost**: `0.7331` (Best params: `learning_rate: 0.01`, `max_depth: 5`, `n_estimators: 100`)

### Threshold Calibration
By moving away from the default threshold of `0.5` and finding the mathematically optimal threshold over validation folds, we significantly boosted model robustness on the holdout test set:
*   **Logistic Regression**: Shifting decision threshold to `0.602` improved **Balanced Accuracy** to **0.6826** and **F1-Score** to **0.5172**.

## 🎯 Business Interpretation
In blood donation campaigns, classification errors carry asymmetric operational and financial costs:
*   **False Positives** (Predicting a donor will donate, but they do not): Results in a minor operational cost of sending promotional messages, emails, or phone outreach.
*   **False Negatives** (Predicting a donor will not donate, but they actually would): Results in a **critical shortage of blood**, potentially delaying life-saving surgeries. 
*   **Strategic Choice**: Consequently, the decision threshold must be calibrated to favor **high recall (sensitivity)** to capture as many potential donors as possible, even if it slightly reduces precision.

## 🚀 Getting Started

### Prerequisites
Install the required dependencies:
```bash
pip install -r requirements.txt
