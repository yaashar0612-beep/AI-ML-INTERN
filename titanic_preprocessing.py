"""
Titanic Dataset Preprocessing Pipeline
========================================
Steps:
1. Import & explore the dataset
2. Handle missing values (median/mode imputation)
3. Encode categorical features
4. Standardize numerical features
5. Detect & remove outliers using IQR (visualized with boxplots)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder

sns.set_style("whitegrid")
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 120)

RAW_PATH = 'data/Titanic-Dataset.csv'
PLOT_DIR = 'images'

# -----------------------------------------------------------------------
# STEP 1: IMPORT & EXPLORE
# -----------------------------------------------------------------------
print("="*70)
print("STEP 1: IMPORT & EXPLORE THE DATASET")
print("="*70)

df = pd.read_csv(RAW_PATH)

print(f"\nShape (rows, columns): {df.shape}")
print(f"\nColumn names: {list(df.columns)}")

print("\n--- Data types (df.dtypes) ---")
print(df.dtypes)

print("\n--- df.info() ---")
df.info()

print("\n--- First 5 rows ---")
print(df.head())

print("\n--- Missing values per column ---")
print(df.isnull().sum())

print("\n--- Statistical summary (numeric columns) ---")
print(df.describe())

# -----------------------------------------------------------------------
# STEP 2: HANDLE MISSING VALUES
# -----------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 2: HANDLE MISSING VALUES")
print("="*70)

# Age: numeric, slightly skewed -> impute with MEDIAN (robust to outliers)
age_median = df['Age'].median()
df['Age'] = df['Age'].fillna(age_median)
print(f"\n'Age' missing values filled with median = {age_median}")

# Embarked: categorical with only 2 missing -> impute with MODE (most frequent)
embarked_mode = df['Embarked'].mode()[0]
df['Embarked'] = df['Embarked'].fillna(embarked_mode)
print(f"'Embarked' missing values filled with mode = '{embarked_mode}'")

# Cabin: ~77% missing -> too sparse to impute meaningfully.
# Instead of dropping the column entirely, engineer a useful binary feature:
# whether the passenger HAD a recorded cabin (often correlates with class/survival),
# then drop the raw high-cardinality/mostly-missing Cabin column.
df['Has_Cabin'] = df['Cabin'].notna().astype(int)
df = df.drop(columns=['Cabin'])
print("'Cabin' column dropped (87% missing); replaced with binary 'Has_Cabin' feature")

# Drop columns that aren't useful as numeric model features
# (PassengerId = row index, Name/Ticket = high-cardinality free text identifiers)
df = df.drop(columns=['PassengerId', 'Name', 'Ticket'])
print("Dropped non-predictive identifier columns: PassengerId, Name, Ticket")

print("\n--- Missing values AFTER cleaning ---")
print(df.isnull().sum())

# -----------------------------------------------------------------------
# STEP 3: ENCODE CATEGORICAL FEATURES
# -----------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 3: CONVERT CATEGORICAL FEATURES TO NUMERICAL")
print("="*70)

print("\nCategorical columns to encode: 'Sex', 'Embarked'")

# Sex: binary category -> Label Encoding (male=1, female=0)
le_sex = LabelEncoder()
df['Sex'] = le_sex.fit_transform(df['Sex'])
print(f"'Sex' label-encoded -> classes: {list(le_sex.classes_)} mapped to {list(range(len(le_sex.classes_)))}")

# Embarked: 3 unordered categories -> One-Hot Encoding (avoids implying false order)
df = pd.get_dummies(df, columns=['Embarked'], prefix='Embarked', drop_first=True)
print("'Embarked' one-hot encoded (drop_first=True to avoid multicollinearity)")
print(f"New columns added: {[c for c in df.columns if 'Embarked' in c]}")

print("\n--- Data after encoding ---")
print(df.head())
print("\n--- Data types after encoding ---")
print(df.dtypes)

# -----------------------------------------------------------------------
# STEP 4: NORMALIZE / STANDARDIZE NUMERICAL FEATURES
# -----------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 4: STANDARDIZE NUMERICAL FEATURES")
print("="*70)

# Standardize continuous numeric columns (mean=0, std=1) using StandardScaler.
# We standardize (not min-max normalize) because Age/Fare have outliers/skew,
# and standardization is more robust to that than min-max scaling.
num_cols = ['Age', 'Fare', 'SibSp', 'Parch']

scaler = StandardScaler()
df_scaled = df.copy()
df_scaled[num_cols] = scaler.fit_transform(df[num_cols])

print(f"\nStandardized columns: {num_cols}")
print("\n--- Before scaling (describe) ---")
print(df[num_cols].describe().loc[['mean', 'std']])
print("\n--- After scaling (describe) ---")
print(df_scaled[num_cols].describe().loc[['mean', 'std']])

df = df_scaled

# -----------------------------------------------------------------------
# STEP 5: VISUALIZE & REMOVE OUTLIERS (IQR METHOD)
# -----------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 5: VISUALIZE OUTLIERS (BOXPLOTS) & REMOVE THEM")
print("="*70)

outlier_check_cols = ['Age', 'Fare', 'SibSp', 'Parch']

# Use ORIGINAL (unscaled) values for boxplots -> much easier to interpret in real units
# (e.g. "Fare > 65" is meaningful; "Fare z-score > 0.7" is not, visually).
df_unscaled_ref = pd.read_csv(RAW_PATH)
df_unscaled_ref['Age'] = df_unscaled_ref['Age'].fillna(age_median)

# --- Boxplots BEFORE outlier removal (original units) ---
fig, axes = plt.subplots(1, len(outlier_check_cols), figsize=(16, 5))
for i, col in enumerate(outlier_check_cols):
    sns.boxplot(y=df_unscaled_ref[col], ax=axes[i], color='skyblue')
    axes[i].set_title(f'{col} (Before)')
plt.tight_layout()
plt.savefig(f'{PLOT_DIR}/boxplots_before.png', dpi=120)
plt.close()
print(f"\nSaved: boxplots_before.png")

# --- Detect outliers using IQR method on the ORIGINAL (unscaled) Age/Fare values ---

def get_iqr_bounds(series):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return lower, upper

mask = pd.Series(True, index=df.index)
print()
for col in ['Age', 'Fare']:  # SibSp/Parch are count-like, skip aggressive IQR removal on them
    lower, upper = get_iqr_bounds(df_unscaled_ref[col])
    col_mask = (df_unscaled_ref[col] >= lower) & (df_unscaled_ref[col] <= upper)
    n_outliers = (~col_mask).sum()
    print(f"'{col}': IQR bounds = [{lower:.2f}, {upper:.2f}] -> {n_outliers} outliers flagged")
    mask &= col_mask

print(f"\nTotal rows flagged as outliers (Age or Fare out of bounds): {(~mask).sum()}")
print(f"Rows before removal: {len(df)}")

df_clean = df[mask].reset_index(drop=True)
df_unscaled_clean = df_unscaled_ref[mask].reset_index(drop=True)

print(f"Rows after removal: {len(df_clean)}")

# --- Boxplots AFTER outlier removal (original units, for direct before/after comparison) ---
fig, axes = plt.subplots(1, len(outlier_check_cols), figsize=(16, 5))
for i, col in enumerate(outlier_check_cols):
    sns.boxplot(y=df_unscaled_clean[col], ax=axes[i], color='lightgreen')
    axes[i].set_title(f'{col} (After)')
plt.tight_layout()
plt.savefig(f'{PLOT_DIR}/boxplots_after.png', dpi=120)
plt.close()
print(f"\nSaved: boxplots_after.png")

# -----------------------------------------------------------------------
# FINAL OUTPUT
# -----------------------------------------------------------------------
print("\n" + "="*70)
print("FINAL CLEANED DATASET")
print("="*70)
print(f"\nFinal shape: {df_clean.shape}")
print("\nFinal columns:", list(df_clean.columns))
print("\nFirst 5 rows of final cleaned & preprocessed data:")
print(df_clean.head())
print("\nMissing values check:")
print(df_clean.isnull().sum().sum(), "total missing values remaining")

output_path = 'data/titanic_cleaned.csv'
df_clean.to_csv(output_path, index=False)
print(f"\nSaved cleaned dataset to: {output_path}")
