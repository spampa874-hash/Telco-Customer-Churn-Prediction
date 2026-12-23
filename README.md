# Telco Customer Churn Prediction

## 1. Project Overview

Customer churn is a major challenge for telecommunications companies. Identifying customers who are likely to leave allows businesses to take proactive retention measures.

This project develops a Machine Learning classification system to predict whether a customer will churn (`Yes`) or stay (`No`) using customer demographics, account information, and subscribed services.

The primary objective is to identify as many potential churners as possible while maintaining a reasonable balance between Precision and Recall.

## 2. Dataset

The project uses the IBM Telco Customer Churn dataset.

- **Total records:** 7,043
- **Total columns:** 21
- **Target variable:** Churn (Yes / No)
- **Target variable:** Churn
- **Classes:** Yes / No

The dataset contains information about:
- Customer demographics
- Account information
- Internet and phone services
- Contract details
- Payment methods
- Monthly and total charges

## 3. Data Preprocessing

The following preprocessing steps were performed:

- Converted `TotalCharges` into numerical format.
- Handled 11 missing values in `TotalCharges`.
- Removed `customerID` from the predictive features.
- Separated independent features and target variable.
- Performed stratified train-test splitting.
- Applied median imputation and standard scaling to numerical features.
- Applied constant imputation and standard scaling to `TotalCharges`.
- Applied most-frequent imputation and One-Hot Encoding to categorical features.

Preprocessing was implemented using Scikit-learn Pipelines and ColumnTransformer to maintain a consistent workflow and prevent data leakage during cross-validation.

## 4. Exploratory Data Analysis

EDA was performed to understand customer behaviour and identify patterns associated with churn.

Some important observations:

- Customers with month-to-month contracts showed higher churn rates.
- Customers with shorter tenure were more likely to churn.
- Customers without Online Security and Tech Support showed higher churn rates.
- Electronic check users had comparatively higher churn rates.
- Customers with two-year contracts showed significantly lower churn rates.

## 5. Machine Learning Models

The following classification algorithms were implemented:

1. Logistic Regression
2. Balanced Logistic Regression
3. K-Nearest Neighbors (KNN)
4. Decision Tree
5. Random Forest

### Class Imbalance

The target variable was imbalanced:

- No Churn: 73.46%
- Churn: 26.54%

To address this, Balanced Logistic Regression was implemented using `class_weight='balanced'`.

## 6. Model Optimization

Several techniques were used to improve model performance:

### Hyperparameter Tuning
GridSearchCV was used to identify suitable hyperparameters for each model.

### Nested Cross-Validation
Nested Stratified K-Fold Cross-Validation was implemented:

- **Inner CV:** Hyperparameter selection.
- **Outer CV:** Generation of out-of-fold predictions using models tuned independently within each outer training fold.

This provided out-of-fold probabilities for threshold analysis.

### Threshold Optimization
Instead of relying only on the default classification threshold of 0.5, multiple thresholds were evaluated.

Thresholds were selected separately for each model based on the highest F1-score obtained from nested out-of-fold predictions.

The selected thresholds were subsequently evaluated on the test set.

## 7. Final Model Selection

The final model selected was:

**Tuned Balanced Logistic Regression**

The model was selected because of its strong Recall and relatively simple interpretation.

### Final Test Results

| Metric | Score |
|---|---:|
| Accuracy | 74.24% |
| Precision | 50.96% |
| Recall | 78.34% |
| F1-Score | 61.75% |
| ROC-AUC | 84.14% |
| Average Precision | 63.45% |

The test set was used during model comparison and final model selection, so these results should be interpreted with that limitation in mind.

**Classification Threshold:** 0.5

### Confusion Matrix

| | Predicted No | Predicted Yes |
|---|---:|---:|
| Actual No | 753 | 282 |
| Actual Yes | 81 | 293 |

The model correctly identifies 293 out of 374 actual churners, achieving a Recall of approximately 78.34%.

This selection prioritizes identifying potential churners, even at the cost of some false-positive predictions.

## 8. Feature Interpretation

Feature interpretation was performed using:

- Logistic Regression coefficients
- Random Forest feature importances

Important features included:

- Contract type
- Customer tenure
- Internet service type
- Online Security
- Tech Support
- Payment Method
- Total Charges

Logistic Regression coefficients indicate the direction of association with churn, while Random Forest feature importances indicate the relative contribution of features to the model.

These relationships should not be interpreted as causal effects.

## 9. Model Saving

The final model was saved using Joblib.

The saved model bundle contains:

- The complete preprocessing and classification pipeline.
- The selected classification threshold.

The model was refitted on the full dataset before saving.
The reported test metrics were obtained before this final refitting step.

## 10. Project Structure

```text
Telco-Customer-Churn-Prediction/
│
├── Telco-Customer-Churn.py
├── Telco-Customer-Churn.csv
├── Telco-Customer-ChurnModel.pkl
└── README.md
```

## 11. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Git and GitHub

## 12. How to Run the Project

Clone the repository:

```bash
git clone https://github.com/spampa874-hash/Telco-Customer-Churn-Prediction.git
```

Navigate to the project directory:

```bash
cd Telco-Customer-Churn-Prediction
```

Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

Run the Python script:

```bash
python Telco-Customer-Churn.py
```

## 13. Limitations

- The model is trained on a single publicly available dataset.
- The dataset does not provide a time-based customer churn history.
- Threshold selection and model comparison were performed on the available dataset; independent external validation is still needed.
- Model performance may vary on real-world telecommunications data.

## 14. Conclusion

This project demonstrates an end-to-end Machine Learning workflow for customer churn prediction, covering data cleaning, exploratory data analysis, preprocessing, classification, hyperparameter tuning, nested cross-validation, threshold optimization, model interpretation, and model deployment preparation.

The final Balanced Logistic Regression model achieved a Recall of 78.34%, making it a reasonable choice when identifying potential churners is a priority.