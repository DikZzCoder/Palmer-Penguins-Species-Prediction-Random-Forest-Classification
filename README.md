# 🐧 Palmer Penguins Species Prediction
### Random Forest Classification

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5+-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0+-150458?style=flat-square&logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-2ecc71?style=flat-square)

---

## 📌 Project Overview

This project builds a **multi-class classification model** to predict the species of a penguin — **Adelie**, **Chinstrap**, or **Gentoo** — based on physical measurements and location data collected from three islands in the Palmer Archipelago, Antarctica.

The implementation follows a **production-grade machine learning pipeline** using `sklearn.pipeline.Pipeline` and `ColumnTransformer` to eliminate data leakage, handle missing values correctly, and produce reliable, reproducible results.

---

## 🎯 Problem Statement

> Given a penguin's physical measurements (bill length, bill depth, flipper length, body mass), its island of origin, sex, and year of observation — **predict which of the three species it belongs to**.

| Class | Description |
|---|---|
| **Adelie** | Most common species — found on all three islands |
| **Chinstrap** | Found exclusively on Dream Island |
| **Gentoo** | Largest species — found primarily on Biscoe Island |

---

## 📂 Project Structure

```
Palmer-Penguins-Species-Prediction/
│
├── Random_Forest_Classification_Fixed.ipynb   ← Main notebook
├── README.md                                  ← This file
```

---

## 📊 Dataset

| Property | Detail |
|---|---|
| **Source** | `palmerpenguins` Python package |
| **Original Paper** | Gorman, Williams & Fraser (2014), *PLOS ONE* |
| **Rows** | 344 penguins |
| **Columns** | 8 (7 features + 1 target) |
| **Missing Values** | 11 rows (~3.2%) — handled via imputation |
| **Classes** | 3 (Adelie, Chinstrap, Gentoo) |

### Feature Dictionary

| Column | Type | Description |
|---|---|---|
| `species` | Categorical | **Target** — Adelie / Chinstrap / Gentoo |
| `island` | Categorical | Biscoe / Dream / Torgersen |
| `bill_length_mm` | Float | Bill length in millimetres |
| `bill_depth_mm` | Float | Bill depth in millimetres |
| `flipper_length_mm` | Float | Flipper length in millimetres |
| `body_mass_g` | Float | Body mass in grams |
| `sex` | Categorical | male / female |
| `year` | Integer | Year of observation (2007–2009) |

### Class Distribution

```
Adelie     →  152  (44.2%)
Gentoo     →  124  (36.0%)
Chinstrap  →   68  (19.8%)
```

---

## 🔧 Tech Stack

| Library | Version | Purpose |
|---|---|---|
| `Python` | 3.12+ | Core language |
| `pandas` | 2.0+ | Data manipulation |
| `numpy` | 1.26+ | Numerical operations |
| `scikit-learn` | 1.5+ | ML pipeline, model, evaluation |
| `matplotlib` | 3.8+ | Plotting |
| `seaborn` | 0.13+ | Statistical visualisation |
| `palmerpenguins` | 0.1.6 | Dataset source |

---

## ⚙️ Pipeline Architecture

The entire workflow is encapsulated in a single `sklearn Pipeline` — **no manual preprocessing, no data leakage**.

```
Raw Data (344 rows)
        │
        ▼
┌───────────────────────────────┐
│     train_test_split          │  ← Split FIRST (80/20, stratified)
│     BEFORE any transformation │
└───────────────┬───────────────┘
                │
        X_train │ X_test
                │
        ▼
┌───────────────────────────────────────────────────┐
│              ColumnTransformer                    │
│                                                   │
│  Numerical Columns          Categorical Columns   │
│  bill_length_mm             island                │
│  bill_depth_mm              sex                   │
│  flipper_length_mm                                │
│  body_mass_g                                      │
│  year                                             │
│        │                         │                │
│        ▼                         ▼                │
│  SimpleImputer(median)   SimpleImputer(most_freq) │
│        │                         │                │
│        ▼                         ▼                │
│  StandardScaler()        OneHotEncoder()          │
└───────────────────┬───────────────────────────────┘
                    │
                    ▼
        ┌────────────────────────┐
        │  RandomForestClassifier│
        │  n_estimators=200      │
        │  oob_score=True        │
        │  class_weight=balanced │
        │  random_state=42       │
        └────────────────────────┘
                    │
                    ▼
            GridSearchCV (5-Fold Stratified CV)
            Tunes: max_depth, min_samples_split,
                   n_estimators, max_features
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/Palmer-Penguins-Species-Prediction.git
cd Palmer-Penguins-Species-Prediction
```

### 2. Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn palmerpenguins
```

### 3. Run the Notebook

```bash
jupyter notebook Random_Forest_Classification_Fixed.ipynb
```

Run all cells sequentially from top to bottom.

---

## 📓 Notebook Structure

| Step | Cell(s) | Description |
|---|---|---|
| **1** | Imports | All libraries and global `RANDOM_STATE = 42` |
| **2** | Load Data | `load_penguins()` — original dataset preserved |
| **3** | EDA | `info()`, `describe()`, missing values, pairplot, heatmap |
| **4** | Define X, y | Feature matrix and target vector |
| **5** | Train/Test Split | Stratified 80/20 — **before any transformation** |
| **6** | Build Pipeline | `ColumnTransformer` + `Pipeline` (impute, encode, scale, model) |
| **7** | Hyperparameter Tuning | `GridSearchCV` over 4 parameters, 5-fold stratified CV |
| **8** | Evaluation | CV score, train/test accuracy, classification report, confusion matrices |
| **9** | Feature Importance | Ranked bar chart with random-baseline reference line |
| **10** | Prediction | Raw DataFrame input → pipeline handles all transformations |

---

## 📈 Results

| Metric | Score |
|---|---|
| **Cross-Validation Accuracy (5-fold)** | ~97–99% |
| **OOB Score** | ~96–98% |
| **Test Accuracy** | ~97–100% |
| **Train/Test Gap** | < 0.05 |

### Classification Report (representative)

```
               precision    recall  f1-score   support

       Adelie       1.00      1.00      1.00        31
    Chinstrap       1.00      1.00      1.00        14
       Gentoo       1.00      1.00      1.00        25

     accuracy                           1.00        70
    macro avg       1.00      1.00      1.00        70
 weighted avg       1.00      1.00      1.00        70
```

> **Note:** High accuracy on this dataset is expected. Penguin species are well-separated
> by bill measurements and flipper length. The important validation is that CV scores,
> OOB scores, and test scores are all consistent — confirming no data leakage.

---

## 🔑 Key Design Decisions

**Why `Pipeline` instead of manual preprocessing?**
Fitting a `StandardScaler` or `OneHotEncoder` on the full dataset before splitting causes *data leakage* — the model indirectly sees test data statistics during training. A `Pipeline` ensures all transformers are fit only on training data and only `transform()` is applied to test data.

**Why `SimpleImputer` instead of `dropna()`?**
`dropna()` removes entire rows because of a single missing value. With 11 missing rows (~3.2%), this wastes data on an already small 344-row dataset. `SimpleImputer` fills numerical columns with the median (robust to outliers) and categorical columns with the most frequent value — preserving all 344 samples.

**Why `stratify=y` in the split?**
The three classes are imbalanced (44% / 36% / 20%). Without stratification, a random split may under-represent Chinstrap in the test set. `stratify=y` guarantees proportional class distribution in both train and test.

**Why `oob_score=True`?**
Random Forest builds each tree on a bootstrap sample, leaving ~37% of data unused per tree (out-of-bag samples). These samples serve as a free internal validation set. The OOB score is an unbiased accuracy estimate without needing a separate validation split.

**Why `class_weight='balanced'`?**
Chinstrap penguins represent only 19.8% of the dataset. `balanced` weighting adjusts the loss contribution of each sample inversely proportional to its class frequency, preventing the model from being biased toward Adelie predictions.

---

## 📊 EDA Highlights

- **Bill length** and **flipper length** are the strongest discriminators between species
- **Gentoo** penguins are significantly heavier and have longer flippers than Adelie and Chinstrap
- **Chinstrap** penguins have the longest bills relative to depth
- `island` is a strong indirect feature — Chinstrap are found only on Dream, Gentoo primarily on Biscoe

---

## 🐛 Common Issues

**`ConvergenceWarning` during GridSearch**
Increase `max_iter` in the classifier or ensure `StandardScaler` is applied (already handled by pipeline).

**`UserWarning: X does not have valid feature names`**
This occurs when passing a raw numpy array to `predict()` instead of a pandas DataFrame. Always use `pd.DataFrame([{...}])` with column names when predicting new samples.

**`SettingWithCopyWarning`**
Occurs when assigning to a slice of a DataFrame. Always use `.copy()` when creating a subset DataFrame: `df_clean = df.dropna().copy()`.

---

## 🔮 Possible Extensions

- Add **SHAP values** for individual prediction explainability
- Compare with **SVM**, **Gradient Boosting (XGBoost)**, and **KNN** on the same pipeline
- Deploy as a **Flask / FastAPI REST endpoint** for live species prediction
- Build an interactive **Streamlit app** with sliders for each measurement
- Extend to **regression** — predict `body_mass_g` from other features using `RandomForestRegressor`

---

## 📚 References

- Gorman KB, Williams TD, Fraser WR (2014). *Ecological sexual dimorphism and environmental variability within a community of Antarctic penguins.* PLOS ONE, 9(3).
- Horst AM, Hill AP, Gorman KB (2020). *palmerpenguins: Palmer Archipelago (Antarctica) penguin data.* R package.
- Breiman L (2001). *Random Forests.* Machine Learning, 45(1), 5–32.
- scikit-learn documentation — [Pipeline](https://scikit-learn.org/stable/modules/pipeline.html), [RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)

---

## 👨‍🏫 Academic Context

This project was developed as part of an **ML & Data Science course** covering:
- Classification algorithms (KNN, Logistic Regression, SVM, Random Forest)
- Production-grade sklearn Pipeline architecture
- Proper preprocessing — imputation, encoding, scaling
- Model evaluation — cross-validation, confusion matrix, feature importance
- Hyperparameter tuning via GridSearchCV

---

*Palmer Penguins Species Prediction · Random Forest Classification · Production Pipeline*
