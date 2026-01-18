# Student Depression Classification

## 1. Introduction

Student mental health has become a major concern for universities worldwide. Rising academic pressure, financial stress, and social isolation have contributed to an increasing prevalence of depression among students. Early identification of at-risk individuals is crucial, as untreated depression can lead to poor academic performance, dropout, and, in severe cases, a heightened risk of self-harm. In this project, we use the publicly available Student Depression dataset from Kaggle as a case study to build predictive models that distinguish between depressed and non-depressed students. The dataset contains survey-based features related to suicidal thoughts, academic pressure, financial stress, sleep patterns, and lifestyle factors.

Our goal is not only to achieve strong predictive performance but also to systematically compare different training losses and model classes. Specifically, we implement several glass-box models (logistic regression, decision tree) and black-box models (gradient boosting, random forest). Each model is trained using both standard L2 loss and an alternative surrogate classification loss, and evaluated using validation AUC. For the final selected model, we determine an optimal decision threshold by minimizing a cost-sensitive evaluation loss that penalizes missed depressed students more heavily. We then employ SHAP to provide both global and local interpretability of the model’s predictions.

---

## 2. Methodology

### 2.1 Data Preprocessing

#### Data Cleaning and Feature Engineering
- Filtered dataset to keep only entries with profession = “student”.
- Removed irrelevant columns such as City and Id.
- Created a new variable **Total Pressure** by summing **Academic Pressure** and **Work Pressure**.

#### Encoding
- **Ordinal encoding** for ordered variables such as Sleep Duration, Dietary Habits, and Degree.
- **Binary encoding** for categorical risk factors such as Gender, Suicidal Thoughts, and Family History.
- Missing values (e.g., Financial Stress) were imputed using median values.

---

### 2.2 Feature Selection and Overfitting Assessment

The final model uses 12 features:
- Total Pressure, CGPA, Financial Stress, Age, Work/Study Hours, Sleep Duration, Dietary Habits, Degree, Study Satisfaction, Gender, Suicidal Thoughts, Family History.

To assess overfitting, the **Events Per Variable (EPV)** rule was applied. With 12 features and 16,307 positive depression cases, the EPV ratio is approximately **1,359**, far exceeding the recommended minimum of 10. This indicates low risk of overfitting due to high dimensionality.

The dataset was found to be relatively balanced:
- **58.5% Depressed**
- **41.5% Healthy**

Therefore, **AUC** was selected as the primary performance metric instead of accuracy.

---

### 2.3 General Modeling Pipeline

We follow a standard supervised learning pipeline with:
- Training set
- Validation set
- Test set

We compare glass-box and black-box models:

#### Models implemented:
**Glass-box**
- Logistic Regression
- Decision Tree
- Linear SVM

**Black-box**
- Gradient Boosting
- Random Forest
- Artificial Neural Network (ANN)

Each model is trained using:
- **L2 loss**
- **Surrogate classification loss** (e.g., logistic loss, hinge loss, entropy, exponential loss)

Validation AUC is used for model comparison.

For the selected model, an optimal decision threshold is chosen by minimizing a cost-sensitive loss that penalizes false negatives more heavily:

EvalLoss = cost_FN * FN + cost_FP * FP


---

### 2.4 Interpretability (SHAP)

We use **SHAP** to interpret the final model:
- **Global interpretation:** feature importance using SHAP values.
- **Local interpretation:** force plots showing how each feature affects individual predictions.

---

## 3. Empirical Results

### 3.1 Model Evaluation (Validation AUC)

The validation AUC scores for all model-loss combinations were tightly clustered around **0.92**.  
The best-performing model was **Linear SVM with hinge loss (AUC = 0.9228)**, followed by logistic regression and ANN. Gradient Boosting and Random Forest achieved AUC scores around **0.919–0.920**.

### 3.2 Final Model Selection

Although Linear SVM achieved the highest AUC, the final chosen model was **Gradient Boosting**, because:
- Comparable performance
- Supports **TreeSHAP** for interpretability
- Captures non-linear interactions

### 3.3 Threshold Optimization

Cost ratio used:
- **False Negative cost = 5**
- **False Positive cost = 1**

Optimal threshold found ≈ **0.095**, resulting in:
- High recall for depressed students
- Increased false positives (acceptable tradeoff)

### 3.4 SHAP Interpretation

Top features influencing depression risk:
- Suicidal Thoughts
- Total Pressure
- Financial Stress

---

## 4. Conclusion

This project systematically compares glass-box and black-box models under both L2 and surrogate classification losses. The best model was selected using validation AUC and further optimized using a cost-sensitive threshold. SHAP analyses confirmed that Suicidal Thoughts, Total Pressure, and Financial Stress are dominant predictors of student depression.

---

## 5. Project Structure


Student_Depression_Classification/
├── data/
├── docs/
├── notebooks/
├── .gitignore
├── README.md
└── requirements.txt


---

## 6. Dataset Source

Student Depression Dataset — Kaggle  
(https://www.kaggle.com/datasets/adilshamim8/student-depression-dataset)

