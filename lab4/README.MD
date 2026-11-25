
## Classification and Regression Using Machine Learning Pipelines

## 1. Introduction

This laboratory focuses on building and evaluating machine learning models for classification and regression problems. It demonstrates how to prepare data, handle missing values, build preprocessing pipelines, compare different algorithms using cross-validation, and tune model hyperparameters.

Two experiments were conducted:

- **Experiment A – Classification:** Predict whether a support ticket will be escalated.
- **Experiment B – Regression:** Predict the resolution time of a support ticket in hours.

The experiments use Scikit-learn pipelines to ensure that preprocessing is performed correctly and to prevent data leakage.

## 2. Objectives

The main objectives of this laboratory are:

- Build leakage-safe classification and regression pipelines.
- Apply appropriate preprocessing techniques to numerical and categorical features.
- Compare different machine learning models using cross-validation.
- Tune model hyperparameters using GridSearchCV.
- Evaluate the selected models using an independent test dataset.
- Interpret model performance, fold variability, and limitations.

## 3. Experimental Environment

The experiments were implemented using Python and the following libraries:

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

### Dataset Description

Two datasets were used:

**Classification dataset:** `classification_escalation.csv`

- Total records: 900
- Target variable: `escalated`
- Target classes: 0 (not escalated) and 1 (escalated)

**Regression dataset:** `resolution_time_regression.csv`

- Total records: 800
- Target variable: `resolution_time_hours`
- Target represents the time required to resolve a support ticket.

The `ticket_id` column was excluded from both experiments because it is an identifier rather than a meaningful predictive feature.

## 4. Experiment A: Classification

### 4.1 Problem Framing

The objective is to predict whether a support ticket will be escalated.

This is a binary classification problem because the target variable has two possible values:

- `0`: Not escalated
- `1`: Escalated

The classification dataset contains 709 non-escalated tickets and 191 escalated tickets. Therefore, the dataset is imbalanced.

### 4.2 Data Preparation

The target variable was separated from the input features. The `ticket_id` column was removed.

The dataset was divided into training and testing sets using an 80:20 split.

A stratified split was used to preserve the class distribution in both datasets.

- Training records: 720
- Testing records: 180
- Random state: 42

### 4.3 Preprocessing

Different preprocessing techniques were applied depending on the feature type.

**Numerical features:**

- `complexity_score`
- `team_experience_years`
- `customer_tenure_months`

Numerical preprocessing:

1. Missing values were replaced using the median.
2. StandardScaler was applied to standardize numerical values.

**Categorical features:**

- `priority`
- `channel`

Categorical preprocessing:

1. Missing values were replaced using the most frequent value.
2. OneHotEncoder was used to convert categorical values into numerical representations.
3. `handle_unknown="ignore"` was used to handle previously unseen categories.

A ColumnTransformer combined the numerical and categorical preprocessing steps.

### 4.4 Classification Models

Three classification algorithms were compared:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Decision Tree Classifier

### 4.5 Cross-Validation Strategy

StratifiedKFold with five folds was used.

The primary evaluation metric was the F1-score because the target classes are imbalanced.

The mean and standard deviation of the F1-scores were calculated for each model.

### 4.6 Classification Results

| Model | Mean F1-score | Standard Deviation |
|---|---:|---:|
| Logistic Regression | 0.3927 | 0.0627 |
| K-Nearest Neighbors | 0.3608 | 0.0503 |
| Decision Tree | 0.3307 | 0.0581 |

Logistic Regression achieved the highest mean F1-score among the three candidate models.

### 4.7 Hyperparameter Tuning

Logistic Regression was selected for hyperparameter tuning.

GridSearchCV was used with the following parameter values:

```python
param_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}
```

The best parameter was:

```text
C = 10
```

Best cross-validation F1-score:

```text
0.4226
```

### 4.8 Final Classification Evaluation

The tuned Logistic Regression pipeline was evaluated on the independent test dataset.

**Test F1-score:**

```text
0.3137
```

**Confusion Matrix:**

```text
[[137   5]
 [ 30   8]]
```

| Metric | Class 0 | Class 1 |
|---|---:|---:|
| Precision | 0.8204 | 0.6154 |
| Recall | 0.9648 | 0.2105 |
| F1-score | 0.8867 | 0.3137 |

The model correctly identified 137 non-escalated tickets and 8 escalated tickets.

It produced:

- 5 false positives.
- 30 false negatives.

The low recall for class 1 indicates that the model misses many tickets that should be escalated. Therefore, although the model performs reasonably well at identifying non-escalated tickets, it needs improvement before being used in a real ticket-management system.

## 5. Experiment B: Regression

### 5.1 Problem Framing

The objective is to predict the resolution time of a support ticket in hours.

This is a regression problem because the target variable, `resolution_time_hours`, is continuous numerical data.

### 5.2 Data Preparation

The target variable was separated from the input features, and `ticket_id` was removed.

The dataset was divided into training and testing sets using an 80:20 split.

- Training records: 640
- Testing records: 160
- Random state: 42

### 5.3 Preprocessing

The same preprocessing strategy was applied.

**Numerical features:**

- Median imputation for missing values.
- StandardScaler for feature scaling.

**Categorical features:**

- Most-frequent imputation.
- OneHotEncoder with `handle_unknown="ignore"`.

All preprocessing steps were included inside a Scikit-learn pipeline.

### 5.4 Regression Models

Three regression algorithms were compared:

1. Linear Regression
2. Ridge Regression
3. Decision Tree Regressor

### 5.5 Cross-Validation Strategy

Five-fold KFold cross-validation was used.

The evaluation metric was Mean Absolute Error (MAE).

MAE measures the average absolute difference between actual and predicted values. Lower MAE indicates better performance.

### 5.6 Regression Results

| Model | Mean MAE | Standard Deviation |
|---|---:|---:|
| Linear Regression | 2.0351 | 0.1717 |
| Ridge Regression | 2.0351 | 0.1714 |
| Decision Tree Regressor | 3.2692 | 0.1439 |

Linear Regression and Ridge Regression achieved very similar results. Both performed better than the Decision Tree Regressor based on mean MAE.

### 5.7 Hyperparameter Tuning

Ridge Regression was selected for hyperparameter tuning.

GridSearchCV was used to search the following alpha values:

```python
param_grid = {
    "model__alpha": [0.01, 0.1, 1, 10, 100]
}
```

The best parameter was:

```text
alpha = 0.1
```

Best cross-validation MAE:

```text
2.0351 hours
```

### 5.8 Final Regression Evaluation

The tuned Ridge Regression pipeline was evaluated on the independent test dataset.

| Evaluation Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 2.2301 hours |
| Root Mean Squared Error (RMSE) | 3.4028 hours |

The MAE indicates that the model's predictions differ from the actual resolution times by approximately 2.23 hours on average.

### 5.9 Outlier Analysis

The regression target contains some unusually high resolution times.

Using the IQR method:

- First quartile (Q1): 2.6313
- Third quartile (Q3): 8.3459
- Interquartile range (IQR): 5.7146
- Upper outlier boundary: 16.9178 hours
- Observations above the upper boundary: 10

These observations may represent genuinely difficult tickets. Therefore, they should not automatically be removed without understanding the underlying data.

### 5.10 MAE vs RMSE

MAE calculates the average absolute prediction error.

RMSE calculates the square root of the average squared prediction error.

RMSE penalizes large errors more heavily than MAE.

Because the dataset contains some high resolution times, RMSE is more sensitive to large prediction errors.

## 6. Overall Model Comparison

### Classification

Logistic Regression achieved the highest cross-validation F1-score and was selected for hyperparameter tuning.

However, its test recall for escalated tickets was low. This indicates that additional work is needed to improve the identification of escalated tickets.

### Regression

Ridge Regression achieved the best tuned regression result, with a cross-validation MAE of approximately 2.0351 hours.

Its test MAE was approximately 2.2301 hours, making it the selected regression model.

## 7. Prevention of Data Leakage

Data leakage occurs when information from the testing dataset or future information is used during model training.

The following practices were applied to prevent leakage:

1. The `ticket_id` column was removed because it does not represent a meaningful predictive feature.
2. Training and testing datasets were separated before model evaluation.
3. Missing-value imputation was performed inside preprocessing pipelines.
4. Feature scaling was performed inside preprocessing pipelines.
5. One-hot encoding was included inside the pipeline.
6. Cross-validation was performed using pipelines so preprocessing was fitted separately within each training fold.
7. The test dataset was kept separate during model selection and hyperparameter tuning.
8. The final selected model was evaluated on the test dataset only after model selection.

## 8. Model Selection and Limitations

### Selected Classification Model

**Logistic Regression with C = 10**

Reason:

- It achieved the highest mean cross-validation F1-score among the initial candidate models.
- GridSearchCV improved its best cross-validation F1-score.
- It provides a useful baseline for the escalation prediction task.

Limitation:

- Its recall for escalated tickets was only 21.05% on the test dataset.
- Many escalated tickets were incorrectly predicted as non-escalated.

### Selected Regression Model

**Ridge Regression with alpha = 0.1**

Reason:

- It achieved the lowest tuned cross-validation MAE among the evaluated models.
- It performed better than the Decision Tree Regressor.
- It produced a test MAE of approximately 2.23 hours.

Limitation:

- Large prediction errors remain possible, particularly for tickets with unusually long resolution times.
- The model may need additional features and further validation before deployment.

## 9. Reflection Questions

### 1. Why is stratification important in classification?

Stratification preserves the original class distribution when splitting the dataset.

In this experiment, escalated tickets represent a smaller portion of the dataset. Stratification ensures that both training and testing datasets contain a similar proportion of escalated and non-escalated tickets.

This helps make model evaluation more reliable.

### 2. Why should preprocessing be inside a pipeline?

Preprocessing should be inside a pipeline because it prevents data leakage.

For example, if the median value is calculated using the entire dataset before splitting, information from the test dataset can influence training.

Using a pipeline ensures that preprocessing is fitted only on the appropriate training data during each cross-validation fold.

### 3. What does fold variability tell us?

Fold variability describes how much a model's performance changes across different cross-validation folds.

A low standard deviation indicates that the model performs more consistently across different subsets of the data.

A high standard deviation indicates that model performance changes more significantly depending on the training and validation data.

### 4. Why should the test set be used only once?

The test set provides an independent evaluation of the final selected model.

Repeatedly evaluating models on the test set can influence model selection and cause overfitting to the test data.

Therefore, the test set should remain untouched during model development and hyperparameter tuning.

### 5. What deployment constraints should be considered?

Before deploying these models, several factors should be considered:

- Prediction accuracy and reliability.
- Missing or incorrect input data.
- Changes in incoming ticket patterns.
- Model response time.
- Monitoring model performance.
- Retraining when new data becomes available.
- The cost of false positives and false negatives.

For classification, missing escalated tickets can be particularly costly. Therefore, improving recall for escalated tickets should be a priority before deployment.

## 10. Conclusion

This laboratory demonstrated the development and evaluation of classification and regression models using Scikit-learn pipelines.

For classification, Logistic Regression achieved the best initial cross-validation performance and was selected for hyperparameter tuning. However, the final test results showed that the model needs improvement in identifying escalated tickets.

For regression, Ridge Regression achieved the best tuned performance, with a test MAE of approximately 2.23 hours.

The experiments demonstrated the importance of preprocessing pipelines, cross-validation, hyperparameter tuning, independent test evaluation, and leakage prevention.

Overall, the laboratory provided practical experience in building machine learning workflows and interpreting model performance for real-world prediction problems.

---

## Appendix: Main Implementation Settings

| Setting | Classification | Regression |
| ---     | ---  |  ---     |
| Random state | 42 | 42 |
| Train/test split | 80/20 | 80/20 |
| Cross-validation | StratifiedKFold | KFold |
| Number of folds | 5 | 5 |
| Primary metric | F1-score | MAE |
| Selected model | Logistic Regression | Ridge Regression |
| Best parameter | C = 10 | alpha = 0.1 |
| Test result | F1 = 0.3137 | MAE = 2.2301 hours |

