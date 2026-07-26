# \u2764\ufe0f Disease Prediction from Medical Data

A personal machine learning project exploring how patient health data can be used to predict the likelihood of heart disease.

## \ud83d\udccc Problem Statement

Early detection of heart disease risk from routine clinical measurements — age, cholesterol, blood pressure, chest pain type, and more — can help flag patients who need closer attention. This project builds and compares several classification models to predict whether a patient has heart disease based on this kind of structured medical data.

## \ud83d\udcca Dataset

**[UCI Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)** (combined Cleveland, Hungary, Switzerland, and VA sources)
- 920 patient records
- 13 clinical features: age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG results, max heart rate achieved, exercise-induced angina, ST depression (oldpeak), slope, number of major vessels, and thalassemia status
- Original target (`num`) indicates disease severity (0\u20134); converted to binary (disease present / not present) for this project

## \ud83d\udee0\ufe0f Approach

1. **Data Cleaning:** Handled missing values across several columns (numeric \u2192 median imputation, categorical \u2192 mode imputation), since this combined multi-source dataset has notably more gaps than the classic single-source Cleveland-only version.
2. **Exploratory Data Analysis:** Checked class balance (509 disease-positive vs. 411 disease-negative — reasonably balanced) and examined feature correlation with the target.
3. **Preprocessing:** One-hot encoded categorical features and standardized numeric features with `StandardScaler`.
4. **Model Training:** Trained and compared three classifiers — Logistic Regression, Random Forest, and XGBoost — on an 80/20 stratified train/test split.
5. **Evaluation:** Assessed all three models on accuracy, precision, recall, F1-score, and ROC-AUC, since accuracy alone can be misleading for medical prediction tasks.

## \ud83d\udcc8 Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 84.24% | 84.11% | 88.24% | 86.12% | 0.9032 |
| Random Forest | 84.78% | 84.26% | 89.22% | 86.67% | **0.9032** |
| **XGBoost** | **85.33%** | 83.78% | **91.18%** | **87.32%** | 0.8870 |

### Why recall matters here

In medical prediction, a **false negative** (telling a sick patient they're healthy) is typically far more costly than a false positive. By that lens, **XGBoost** is arguably the strongest model here despite having the lowest ROC-AUC of the three — it catches the highest proportion of actual disease cases (91.18% recall). Random Forest technically edges out on ROC-AUC, but the three models are close enough together that the "best" choice depends on which error type matters more for the use case.

**Class balance & feature correlation:**

![EDA Overview](images/eda_overview.png)

**ROC curves — all three models:**

![ROC Curves](images/roc_curves.png)

**Confusion matrix — best model by ROC-AUC (Random Forest):**

![Confusion Matrix](images/confusion_matrix.png)

**Top 10 feature importances (Random Forest):**

![Feature Importance](images/feature_importance.png)

## \ud83d\udd2d Future Work

- Try additional models (SVM, gradient boosting variants) and hyperparameter tuning to see if the ~85% ceiling can be pushed higher.
- Investigate the specific false negatives more closely — understanding which patient profiles the models miss could reveal gaps in the feature set.
- Apply the same pipeline to a second dataset (e.g., Diabetes or Breast Cancer from UCI) to test how well this approach generalizes across different medical prediction tasks.

## \ud83e\uddf0 Tech Stack

- Python
- Scikit-learn (Logistic Regression, Random Forest, preprocessing, metrics)
- XGBoost
- Pandas & NumPy
- Matplotlib & Seaborn

## \ud83d\ude80 How to Run

```bash
git clone https://github.com/maidaahh238/Disease_Prediction_from_Medical_Data.git
cd Disease_Prediction_from_Medical_Data
pip install -r requirements.txt
jupyter notebook Disease_Prediction.ipynb
```

The notebook automatically downloads the dataset via `kagglehub` — no manual download needed.

## \ud83d\udc64 Author

**Maidah Javed**
[LinkedIn](https://linkedin.com/in/maidah-javed-3667833a4) \u00b7 [GitHub](https://github.com/maidaahh238)
