# data_cleaning.py
# Consumer Lending Risk Insights - data inspection and cleaning
#
# Input files (must be in the same folder as this script):
#   credit_risk_applicants.csv
#   credit_risk_previous_loans.csv
#   credit_risk_metadata.csv
#
# Output files:
#   credit_risk_applicants_cleaned.csv
#   credit_risk_previous_loans_cleaned.csv
#
# Cleaning decisions
# - The special value 365243 in employment / relative-date fields is treated as unavailable (NaN).
# - Negative down-payment amounts and negative down-payment rates are converted to NaN after inspection.
# - Unknown gender (XNA) and unknown family status are treated as missing, no applicants are deleted.
# - Zero credit amounts in previous applications are retained (concentrated in cancelled/refused records).
# - Zero CNT_PAYMENT values are retained (they occur in the Cards portfolio).
# - High-missingness columns are not filled with zero. Missingness can mean the field does not apply.
# - No rows are removed because of missing values.

import pandas as pd
import numpy as np

# ---------------------------------------------------------------
# 1. Load the datasets
# ---------------------------------------------------------------
df_1 = pd.read_csv("credit_risk_applicants.csv")  # Applicants dataset
df_2 = pd.read_csv("credit_risk_previous_loans.csv", encoding='cp1252')  # Previous loans dataset
df_3 = pd.read_csv("credit_risk_metadata.csv", encoding='cp1252')  # Metadata dataset

# ---------------------------------------------------------------
# 2. Basic inspection
# ---------------------------------------------------------------
print("Applicants Dataset:", df_1.shape)
print("Previous Loans Dataset:", df_2.shape)
print("Metadata Dataset:", df_3.shape)

print("Applicants Columns:")
print(df_1.columns.tolist())
print("\nPrevious Loans Columns:")
print(df_2.columns.tolist())
print("\nMetadata Columns:")
print(df_3.columns.tolist())

print("Applicants Dataset Information:")
df_1.info()
print("\nPrevious Loans Dataset Information:")
df_2.info()
print("\nMetadata Dataset Information:")
df_3.info()

# ---------------------------------------------------------------
# 3. Missing values (percentage in each column)
# ---------------------------------------------------------------
m1 = df_1.isna().mean() * 100
print(m1[m1 > 0])

m2 = df_2.isna().mean() * 100
print(m2[m2 > 0])

m3 = df_3.isna().mean() * 100
print(m3[m3 > 0])

# ---------------------------------------------------------------
# 4. Duplicate records
# ---------------------------------------------------------------
print(df_1.duplicated().sum())
print(df_2.duplicated().sum())
print(df_3.duplicated().sum())

# ---------------------------------------------------------------
# 5. Applicants dataset: unusual values
# ---------------------------------------------------------------
# DAYS_EMPLOYED has an anomaly: 365243 is a special value for unknown employment
print(df_1['DAYS_EMPLOYED'].describe())
print((df_1['DAYS_EMPLOYED'] == 365243).sum())  # Counts the special value
df_1['DAYS_EMPLOYED'] = df_1['DAYS_EMPLOYED'].replace(365243, np.nan)  # Replaces the special value with missing
print(df_1['DAYS_EMPLOYED'].isna().sum())

# Income: very high values are kept because they may be genuine
print(df_1['AMT_INCOME_TOTAL'].describe())
print((df_1['AMT_INCOME_TOTAL'] > 1000000).sum())

# Credit amount: large loans are kept because they may be genuine
print(df_1['AMT_CREDIT'].describe())
print((df_1['AMT_CREDIT'] > 2000000).sum())

# Age
print((df_1['DAYS_BIRTH'] / -365).describe())

# Annuity
print(df_1['AMT_ANNUITY'].describe())

# Categorical columns (all categories are kept)
print(df_1['OCCUPATION_TYPE'].value_counts())
print(df_1['NAME_EDUCATION_TYPE'].value_counts())
print(df_1['CODE_GENDER'].value_counts())
print(df_1['NAME_HOUSING_TYPE'].value_counts())
print(df_1['NAME_FAMILY_STATUS'].value_counts())
print(df_1['NAME_INCOME_TYPE'].value_counts())
print(df_1['NAME_CONTRACT_TYPE'].value_counts())

# Target variable
print(df_1['TARGET'].value_counts())
print(df_1['TARGET'].mean() * 100)
print((df_1['TARGET'].value_counts(normalize=True) * 100).round(2))

# Unknown labels are treated as missing (applicants are not deleted)
df_1['CODE_GENDER'] = df_1['CODE_GENDER'].replace('XNA', np.nan)
df_1['NAME_FAMILY_STATUS'] = df_1['NAME_FAMILY_STATUS'].replace('Unknown', np.nan)

# ---------------------------------------------------------------
# 6. Previous loans dataset: category counts
# ---------------------------------------------------------------
print(df_2['NAME_CONTRACT_STATUS'].value_counts())
print(df_2['NAME_CONTRACT_TYPE'].value_counts())
print(df_2['NAME_CASH_LOAN_PURPOSE'].value_counts())
print(df_2['NAME_PAYMENT_TYPE'].value_counts())
print(df_2['NAME_GOODS_CATEGORY'].value_counts())
print(df_2['NAME_CLIENT_TYPE'].value_counts())
print(df_2['NAME_PORTFOLIO'].value_counts())
print(df_2['CHANNEL_TYPE'].value_counts())
print(df_2['CODE_REJECT_REASON'].value_counts())
print(df_2['NAME_YIELD_GROUP'].value_counts())
print(df_2['NAME_PRODUCT_TYPE'].value_counts())
print(df_2['NAME_SELLER_INDUSTRY'].value_counts())
print(df_2['WEEKDAY_APPR_PROCESS_START'].value_counts())
print(df_2['HOUR_APPR_PROCESS_START'].value_counts().sort_index())

# ---------------------------------------------------------------
# 7. Previous loans dataset: numeric checks
# ---------------------------------------------------------------
print(df_2['DAYS_DECISION'].describe())

print(df_2['AMT_CREDIT'].describe())
print((df_2['AMT_CREDIT'] == 0).sum())  # Zero credit amounts are kept
print(df_2[df_2['AMT_CREDIT'] == 0]['NAME_CONTRACT_STATUS'].value_counts())

print(df_2['AMT_ANNUITY'].describe())
print((df_2['AMT_ANNUITY'] == 0).sum())

print(df_2['AMT_GOODS_PRICE'].describe())
print((df_2['AMT_GOODS_PRICE'] == 0).sum())

print(df_2['AMT_DOWN_PAYMENT'].describe())
print((df_2['AMT_DOWN_PAYMENT'] < 0).sum())

print(df_2['CNT_PAYMENT'].describe())
print((df_2['CNT_PAYMENT'] == 0).sum())  # Zero payments are kept
print(df_2[df_2['CNT_PAYMENT'] == 0]['NAME_PORTFOLIO'].value_counts())

print(df_2['RATE_DOWN_PAYMENT'].describe())
print((df_2['RATE_DOWN_PAYMENT'] < 0).sum())

print(df_2['RATE_INTEREST_PRIMARY'].describe())
print(df_2['RATE_INTEREST_PRIVILEGED'].describe())

# ---------------------------------------------------------------
# 8. Previous loans dataset: replace the 365243 placeholder with NaN
# ---------------------------------------------------------------
print(df_2['DAYS_FIRST_DRAWING'].describe())
print((df_2['DAYS_FIRST_DRAWING'] == 365243).sum())
df_2['DAYS_FIRST_DRAWING'] = df_2['DAYS_FIRST_DRAWING'].replace(365243, np.nan)

print(df_2['DAYS_FIRST_DUE'].describe())
print(df_2['DAYS_LAST_DUE'].describe())
df_2['DAYS_FIRST_DUE'] = df_2['DAYS_FIRST_DUE'].replace(365243, np.nan)

print(df_2['DAYS_LAST_DUE_1ST_VERSION'].describe())
df_2['DAYS_LAST_DUE_1ST_VERSION'] = df_2['DAYS_LAST_DUE_1ST_VERSION'].replace(365243, np.nan)

print(df_2['DAYS_LAST_DUE'].describe())
df_2['DAYS_LAST_DUE'] = df_2['DAYS_LAST_DUE'].replace(365243, np.nan)

print(df_2['DAYS_TERMINATION'].describe())
df_2['DAYS_TERMINATION'] = df_2['DAYS_TERMINATION'].replace(365243, np.nan)

# ---------------------------------------------------------------
# 9. Previous loans dataset: negative down payments become NaN
# ---------------------------------------------------------------
print(df_2[df_2['AMT_DOWN_PAYMENT'] < 0][['AMT_DOWN_PAYMENT', 'NAME_CONTRACT_STATUS']])
df_2.loc[df_2['AMT_DOWN_PAYMENT'] < 0, 'AMT_DOWN_PAYMENT'] = np.nan

print(df_2[df_2['RATE_DOWN_PAYMENT'] < 0][['RATE_DOWN_PAYMENT', 'NAME_CONTRACT_STATUS']])
df_2.loc[df_2['RATE_DOWN_PAYMENT'] < 0, 'RATE_DOWN_PAYMENT'] = np.nan

# Interest-rate columns are about 99.64% missing; they are kept in the cleaned file
print(df_2[['RATE_INTEREST_PRIMARY', 'RATE_INTEREST_PRIVILEGED']].count())

# ---------------------------------------------------------------
# 10. Missing values in the previous loans dataset
# ---------------------------------------------------------------
print(df_2.isnull().sum().sort_values(ascending=False).head(15))
print((df_2.isnull().mean() * 100).sort_values(ascending=False).head(15))

# ---------------------------------------------------------------
# 11. Metadata dataset
# ---------------------------------------------------------------
print(df_3.head(10))
print(df_3[df_3['Special'].notnull()][['Table', 'Row', 'Special']])  # Variables with documented special values

# ---------------------------------------------------------------
# 12. Final data-quality review (missing values after cleaning)
# ---------------------------------------------------------------
missing_app = pd.DataFrame({
    'Missing_count': df_1.isna().sum(),
    'Missing_percent': (df_1.isna().mean() * 100).round(2)
})
missing_app = missing_app[missing_app['Missing_count'] > 0].sort_values('Missing_percent', ascending=False)
print(missing_app.head(25))

missing_prev = pd.DataFrame({
    'Missing_count': df_2.isna().sum(),
    'Missing_percent': (df_2.isna().mean() * 100).round(2)
})
missing_prev = missing_prev[missing_prev['Missing_count'] > 0].sort_values('Missing_percent', ascending=False)
print(missing_prev.head(25))

print("Applicants dataset:", df_1.shape)
print("Previous loans dataset:", df_2.shape)
print("Metadata dataset:", df_3.shape)

# ---------------------------------------------------------------
# 13. Export the cleaned CSV files
# ---------------------------------------------------------------
df_1.to_csv('credit_risk_applicants_cleaned.csv', index=False)  # Exports cleaned applicant records
df_2.to_csv('credit_risk_previous_loans_cleaned.csv', index=False)  # Exports cleaned previous-loan records
print("Cleaned files saved.")
