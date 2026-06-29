# Task 1: Data Cleaning & Preprocessing — Titanic Dataset

**AI & ML Internship — Elevate Labs**

## Objective
Clean and preprocess the Titanic dataset to make it ready for machine learning: handle missing values, encode categorical features, scale numeric features, and detect/remove outliers.

## Tools Used
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn

## Files in this repo
```
├── titanic_preprocessing.py      # Main preprocessing script
├── data/
│   ├── Titanic-Dataset.csv       # Original raw dataset
│   └── titanic_cleaned.csv       # Final cleaned & preprocessed dataset
├── images/
│   ├── boxplots_before.png       # Outlier visualization before removal
│   └── boxplots_after.png        # Outlier visualization after removal
└── README.md
```

## How to run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python titanic_preprocessing.py
```

## What I did (step by step)

### 1. Imported & explored the dataset
Loaded the CSV with Pandas and checked `.shape`, `.info()`, `.dtypes`, `.describe()`, and `.isnull().sum()`.
- **891 rows, 12 columns**
- Missing values found in: `Age` (177), `Cabin` (687), `Embarked` (2)

### 2. Handled missing values
- **`Age`** → filled with the **median** (28.0), since age is slightly right-skewed and the median is more robust to outliers than the mean.
- **`Embarked`** → filled with the **mode** (`'S'`), since only 2 values were missing in a categorical column.
- **`Cabin`** → ~77% missing, too sparse to impute reliably. Instead of dropping all signal, I engineered a new binary feature `Has_Cabin` (1 if cabin was recorded, 0 if not) and dropped the original column.
- Dropped `PassengerId`, `Name`, `Ticket` — these are identifiers/free text with no direct predictive value as raw features.

### 3. Encoded categorical features
- **`Sex`** → **Label Encoding** (binary category: male=1, female=0)
- **`Embarked`** → **One-Hot Encoding** (`pd.get_dummies`, `drop_first=True`) since it has 3 unordered categories — one-hot avoids implying a false order, and `drop_first` avoids multicollinearity (dummy variable trap).

### 4. Standardized numerical features
Used **`StandardScaler`** (mean = 0, std = 1) on `Age`, `Fare`, `SibSp`, `Parch`.
Standardization was chosen over min-max normalization because `Fare` in particular has strong outliers/skew — min-max scaling would have been overly compressed by those extreme values.

### 5. Visualized and removed outliers
- Plotted boxplots for `Age`, `Fare`, `SibSp`, `Parch` **before** cleaning (`images/boxplots_before.png`).
- Used the **IQR method** (1.5×IQR rule) on `Age` and `Fare` to flag outliers (170 rows flagged).
- Removed those rows and re-plotted boxplots **after** cleaning (`images/boxplots_after.png`) to confirm the spread tightened up.
- Final cleaned dataset: **721 rows × 10 columns**, fully numeric, zero missing values.

## Interview Questions & Answers

**1. What are the different types of missing data?**
- **MCAR (Missing Completely at Random)** — missingness has no relationship to any data, observed or not (e.g., a sensor randomly drops a reading).
- **MAR (Missing at Random)** — missingness relates to other *observed* variables, but not the missing value itself (e.g., older passengers in this dataset being less likely to have their age recorded due to record-keeping habits of the era).
- **MNAR (Missing Not at Random)** — missingness relates to the value itself that's missing (e.g., people with very high incomes refusing to disclose income).

**2. How do you handle categorical variables?**
Convert them to numbers since most ML algorithms can't use raw text. Common approaches: **Label Encoding** (assign each category an integer — good for ordinal or binary categories), **One-Hot Encoding** (create a binary column per category — good for nominal/unordered categories with low cardinality), **Ordinal Encoding** (when categories have a natural order, e.g., low/medium/high), and for high-cardinality categories, techniques like **frequency encoding** or **target encoding**.

**3. What is the difference between normalization and standardization?**
- **Normalization** (min-max scaling) rescales data to a fixed range, usually [0, 1]. Sensitive to outliers since min/max define the range.
- **Standardization** (z-score scaling) rescales data to have mean = 0 and std = 1. More robust to outliers and generally preferred when data is roughly Gaussian or when outliers are present (e.g., `Fare` in this dataset).

**4. How do you detect outliers?**
Common methods: **IQR method** (values beyond Q1 − 1.5×IQR or Q3 + 1.5×IQR), **Z-score method** (values with |z| > 3 are often flagged), **visual methods** like boxplots, scatter plots, and histograms, and **statistical/model-based methods** like Isolation Forest or DBSCAN for multivariate outliers.

**5. Why is preprocessing important in ML?**
Raw data is messy — it has missing values, inconsistent scales, categorical text, and outliers. Most ML algorithms either can't handle this directly or perform poorly with it (e.g., distance-based algorithms are skewed by unscaled features, and many models error out on missing values or text). Good preprocessing improves model accuracy, training stability, and generalization, and reduces the risk of the model learning from noise rather than signal.

**6. What is one-hot encoding vs label encoding?**
- **Label Encoding** assigns each category an integer (e.g., red=0, green=1, blue=2). Risk: it implies an ordinal relationship/ordering that may not exist, which can mislead some models.
- **One-Hot Encoding** creates a separate binary (0/1) column for each category. No false ordering is implied, but it increases dimensionality, especially with high-cardinality features.
Rule of thumb: use label encoding for ordinal data or tree-based models (which aren't fooled by arbitrary order); use one-hot encoding for nominal/unordered categories, especially with linear models or distance-based algorithms.

**7. How do you handle data imbalance?**
Techniques include: **resampling** — oversampling the minority class (e.g., SMOTE) or undersampling the majority class; **class weighting** — penalizing misclassification of the minority class more heavily during training; **better evaluation metrics** — using precision, recall, F1-score, or ROC-AUC instead of accuracy, since accuracy is misleading on imbalanced data; and **ensemble methods** designed for imbalance, like balanced random forests.

**8. Can preprocessing affect model accuracy?**
Yes, significantly. Poor handling of missing values can introduce bias or reduce usable data; unscaled features can dominate distance-based or gradient-based models; wrong encoding can introduce false relationships; and unaddressed outliers can skew model parameters. Preprocessing choices are often as influential on final model performance as the choice of algorithm itself.
