# Predicting At-Risk Employees at PwC from Glassdoor Reviews

A supervised machine learning project that identifies PwC employees at risk of low satisfaction. The data is ~43,000 public Glassdoor reviews of PwC (2008–2024). We clean and engineer the data, explore it, and compare three tree-based classifiers: **CatBoost**, **Random Forest** and **LightGBM**.

**Team:** Manel Rahali, Soumaya Atoui, Hadiqa Javaid — Supervised Learning course, Albert School (November 2025).

---

## Business use case

HR teams do not need a model that predicts a rating of 3.9 instead of 4.1. They need to know:

- **Who** is at risk of low satisfaction.
- **Where** the risk is higher (country, position level, function).
- **Which signals** come before low satisfaction (recommendation, CEO approval, business outlook).

For this reason, we frame the task as **binary classification**, not regression.

### Target variable

```python
at_risk = 1 if rating <= 3 else 0
```

| Value | Meaning |
|---|---|
| `1` | At risk (dissatisfied or possibly disengaged) |
| `0` | Not at risk (satisfied) |

Ratings are skewed toward 4–5 (mean 3.83). About **32%** of reviews are at risk, so the classes are imbalanced.

---

## How to run

The notebooks were developed in **Google Colab**.

1. Open the notebooks in Colab (or Jupyter) in order `1` → `5`.
2. Upload the CSV files. The notebooks read them from `/content/`. For a local run, change the paths to the repository folder.
3. Install the dependencies:

```bash
pip install pandas numpy matplotlib seaborn missingno scikit-learn category_encoders catboost lightgbm imbalanced-learn openpyxl
```

---

## Dataset

Glassdoor reviews of PwC, scraped from the French-language interface. The raw file is `merged_data_pwc_deteriorated.csv`. After cleaning, the data is in `pwc_cleaned_dataset.csv`, and with the target added in `pwc_with_at_risk.csv` (43,452 rows).

**Final features:** country (65), position level (Intern → Partner), function area (8 groups), employee status (current/former), review year, and three engagement indicators: recommends PwC, approves of CEO, business outlook. Free-text columns (pros, cons, title) are not used.

---

## Repository structure

| Notebook | Content |
|---|---|
| `1_cleaning_pwc.ipynb` | Data cleaning and feature engineering: French dates → datetime, location → country (rule-based mapping), job titles → `position_level` and `function_area` (ordered regex rules), engagement indicators → numeric, first EDA |
| `2_EDA.ipynb` | Exploratory analysis: distributions, missing values, correlation matrix, creation of `at_risk`, at-risk rate by country, level, function, status and year |
| `3_CatBoost.ipynb` | **Main model.** Preprocessing, chronological 80/20 train/test split, CatBoost training and evaluation |
| `4_random_forest_classifier_(Optional).ipynb` | Random Forest with `class_weight='balanced'`, hyperparameter tuning with `RandomizedSearchCV`, feature importance |
| `5_randomforest_&_lightGBM_optional.ipynb` | Random Forest with and without SMOTE, LightGBM with SMOTE, model comparison |
| `Slides.pdf` | Final presentation |

---

## Methodology

1. **Cleaning:** map ~1,200 locations to countries and ~4,200 job titles to seniority levels and function areas.
2. **Preprocessing:** ordinal encoding for position level, one-hot encoding for function area, target or label encoding for country. Missing engagement indicators are imputed with a Random Forest. `rating` is removed from the features.
3. **Modelling:** CatBoost with a chronological split. Random Forest (tuned with `RandomizedSearchCV`) and LightGBM (with SMOTE) with a stratified random split.

---

## Results

Test-set results, as reported in the notebooks. The at-risk class is the positive class.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **CatBoost** | **0.929** | **0.894** | **0.882** | **0.888** | **0.932** |
| LightGBM + SMOTE | 0.755 | 0.59 | 0.73 | 0.66 | 0.838 |
| Random Forest (tuned) | 0.741 | 0.566 | 0.806 | 0.665 | — |
| Random Forest (baseline) | 0.752 | 0.604 | 0.642 | 0.623 | — |
| Random Forest + SMOTE | 0.746 | 0.59 | 0.67 | 0.63 | — |

### Main findings from the EDA
- Employees who approve of the CEO rate PwC above 4.0 on average. Employees who disapprove rate it about 2.2.
- The at-risk rate changes by country, position level and function. Dissatisfaction is structured, not random.
- Review volume increases strongly after 2018, but the at-risk share stays relatively stable.

### Recommendations
- Prioritize HR action by country, role and function. Examples: Hong Kong, Italy, Associates, Audit–Assurance.
- Collect employee feedback every quarter.
- Use the model as an early-warning tool based on engagement indicators.

---

## Limitations

The scores above, especially for CatBoost, are probably **optimistic**:

- **Target leakage through imputation.** The model that fills missing engagement indicators uses `rating` as an input. More than half of these values are imputed, so they carry information about the target into the features.
- **Target encoding on the full dataset.** In `3_CatBoost.ipynb`, the country target encoder is fitted on all rows, including the test set.
- **Test set used for early stopping.** CatBoost uses the test set as `eval_set`, so the test set influences training.
- **Different splits.** CatBoost uses a chronological split; the other models use a random split. The scores are not directly comparable.

**Possible next steps:** impute without `rating` (or keep missing values as their own category), fit all encoders and imputers on the training set only inside a scikit-learn `Pipeline`, use a separate validation set for early stopping, evaluate all models on the same split, add a `DummyClassifier` baseline, and use the free-text `pros` / `cons` with NLP.
