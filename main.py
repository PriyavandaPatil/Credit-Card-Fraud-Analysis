import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings('ignore')

# Load Dataset
df = pd.read_csv('dataset/creditcard.csv')

# Display first 5 rows
print(df.head())

# Dataset Shape
print("\nDataset Shape:")
print(df.shape)

# Dataset Information
print("\nDataset Information:")
df.info()

# Statistical Summary
print("\nStatistical Summary:")
print(df.describe())

## 1. How many transactions are legitimate, and how many are fraudulent?

# Transaction Distribution

print("\nTransaction Distribution:")

transaction_counts = df['Class'].value_counts()

print(transaction_counts)

# Calculate percentages

transaction_percentage = df['Class'].value_counts(normalize=True) * 100

print("\nTransaction Percentage:")
print(transaction_percentage)

# Total Transactions

total_transactions = len(df)

# Legitimate Transactions

legitimate_transactions = (df['Class'] == 0).sum()

# Fraudulent Transactions

fraud_transactions = (df['Class'] == 1).sum()

# Fraud Percentage

fraud_percentage = (fraud_transactions / total_transactions) * 100

# Legitimate Percentage

legitimate_percentage = (legitimate_transactions / total_transactions) * 100

print("\nFraud Analysis Summary")

print("Total Transactions:", total_transactions)

print("Legitimate Transactions:", legitimate_transactions)

print("Fraudulent Transactions:", fraud_transactions)

print("Fraud Percentage:", round(fraud_percentage, 3), "%")

print("Legitimate Percentage:", round(legitimate_percentage, 3), "%")

# Transaction Distribution Visualization

plt.figure(figsize=(9, 6))

ax = sns.countplot(
    x='Class',
    data=df ,
    hue='Class',
    palette={0:"seagreen", 1:"crimson"},
    legend=False
)

plt.title('Legitimate vs Fraudulent Transactions',
          fontsize=14, fontweight='bold',color='royalblue')

plt.xlabel('Transaction Type',color="teal")
plt.ylabel('Number of Transactions',color="teal")

plt.xticks([0, 1], ['Legitimate', 'Fraudulent'])

# Display transaction counts
for container in ax.containers:
    ax.bar_label(container, fmt='%.0f', padding=3)

plt.tight_layout()
plt.show()

## 2. Does the dataset contain any missing values?

# Missing Value Analysis

print("\nMissing Value Analysis:")

missing_values = df.isnull().sum()

print(missing_values)

# Total Missing Values

total_missing = missing_values.sum()

print("\nTotal Missing Values:", total_missing)

# 3. Does the dataset contain duplicate records?

# Duplicate Analysis

print("\nDuplicate Records Analysis:")

duplicate_count = df.duplicated().sum()

print("Total Duplicate Records:", duplicate_count)

# Calculate Duplicate Percentage

duplicate_percentage = (duplicate_count / len(df)) * 100

print("Duplicate Percentage:", round(duplicate_percentage, 3), "%")

# 4. How do transaction amounts differ between legitimate and fraudulent transactions?

# Transaction Amount Analysis

print("\nTransaction Amount Analysis:")

amount_analysis = df.groupby('Class')['Amount'].agg(
    ['count', 'mean', 'median', 'min', 'max', 'sum']
)

print(amount_analysis)

# 5. Compare Average Transaction Amounts

plt.figure(figsize=(9, 6))

amount_comparison = df.groupby('Class')['Amount'].mean()

sns.barplot(
    x=amount_comparison.index,
    y=amount_comparison.values,
    color='teal'
)

plt.title('Average Transaction Amount: Fraud vs Legitimate',
          fontsize=14, fontweight='bold',color='royalblue')

plt.xlabel('Transaction Type', color="green")
plt.ylabel('Average Transaction Amount', color="green")

plt.xticks([0, 1], ['Legitimate', 'Fraudulent'])

plt.tight_layout()
plt.show()

# 6. Transaction Amount Distribution Analysis

plt.figure(figsize=(10, 6))

sns.boxplot(
    x='Class',
    y='Amount',
    data=df,
    showfliers=False
)

plt.title('Transaction Amount Distribution by Class',
          fontsize=16, fontweight='bold')

plt.xlabel('Transaction Type')
plt.ylabel('Transaction Amount')

plt.xticks([0, 1], ['Legitimate', 'Fraudulent'])

plt.tight_layout()
plt.show()

# 7. Time-Based Fraud Analysis

# Convert transaction time from seconds into hours
df['Hour'] = (df['Time'] // 3600) % 24

# Count fraudulent transactions by hour
fraud_by_hour = df[df['Class'] == 1].groupby('Hour').size()

print("\nFraudulent Transactions by Hour:")
print(fraud_by_hour)


# 8. Fraudulent Transactions by Hour - Visualization

plt.figure(figsize=(12, 6))

sns.barplot(
    x=fraud_by_hour.index,
    y=fraud_by_hour.values
)

plt.title('Fraudulent Transactions by Hour',
          fontsize=16, fontweight='bold')

plt.xlabel('Hour of the Day')
plt.ylabel('Number of Fraudulent Transactions')

plt.xticks(range(24))

plt.tight_layout()
plt.show()

# 9. Hourly Transaction Analysis

hourly_analysis = df.groupby(['Hour', 'Class']).size().unstack()

print("\nHourly Transaction Analysis:")
print(hourly_analysis)

# 10. Hourly Fraud Percentage Analysis

hourly_analysis['Fraud_Percentage'] = (
    hourly_analysis[1] /
    (hourly_analysis[0] + hourly_analysis[1])
) * 100

print("\nHourly Fraud Percentage:")
print(hourly_analysis[['Fraud_Percentage']].round(3))

# 11. Transaction Amount Distribution by Fraud Class

plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x='Amount',
    hue='Class',
    bins=50,
    element='step',
    stat='count'
)

plt.title('Transaction Amount Distribution by Class',
          fontsize=16, fontweight='bold')

plt.xlabel('Transaction Amount')
plt.ylabel('Number of Transactions')

plt.tight_layout()
plt.show()

# 12. Fraud Percentage by Transaction Amount Range

df['Amount_Range'] = pd.cut(
    df['Amount'],
    bins=[-1, 100, 500, 1000, 5000, float('inf')],
    labels=['0-100', '100-500', '500-1000',
            '1000-5000', 'Above 5000']
)

amount_fraud_analysis = df.groupby(
    'Amount_Range', observed=False
)['Class'].mean() * 100

print("\nFraud Percentage by Amount Range:")
print(amount_fraud_analysis.round(3))

# 13. Correlation Analysis

correlation = df.corr(numeric_only=True)

fraud_correlation = correlation['Class'].sort_values(
    ascending=False
)

print("\nCorrelation with Fraud:")
print(fraud_correlation)

# 14. Correlation Heatmap

plt.figure(figsize=(16, 12))

sns.heatmap(
    correlation,
    cmap='coolwarm',
    center=0,
    linewidths=0.1
)

plt.title('Correlation Heatmap of Credit Card Transactions',
          fontsize=16, fontweight='bold')

plt.tight_layout()
plt.show()

# 15. Top 10 Features Associated with Fraud

top_features = fraud_correlation.drop('Class').abs().sort_values(
    ascending=False
).head(10)

print("\nTop 10 Features Associated with Fraud:")
print(top_features)

# 16. Top 10 Features Correlation with Fraud

plt.figure(figsize=(10, 6))

sns.barplot(
    x=fraud_correlation[top_features.index].values,
    y=top_features.index
)

plt.title('Top 10 Features Correlated with Fraud',
          fontsize=16, fontweight='bold')

plt.xlabel('Correlation with Fraud')
plt.ylabel('Features')

plt.axvline(x=0, linestyle='--')

plt.tight_layout()
plt.show()

# 17. Export Transaction Summary

transaction_summary = df['Class'].value_counts().reset_index()

transaction_summary.columns = ['Transaction_Type', 'Total_Transactions']

transaction_summary['Transaction_Type'] = transaction_summary[
    'Transaction_Type'
].map({
    0: 'Legitimate',
    1: 'Fraudulent'
})

transaction_summary['Percentage'] = (
    transaction_summary['Total_Transactions'] / len(df)
) * 100

print("\nTransaction Summary:")
print(transaction_summary)

transaction_summary.to_csv(
    'output/transaction_summary.csv',
    index=False
)

print("\nTransaction summary exported successfully!")

# 18. Export Hourly Fraud Analysis

hourly_analysis.to_csv(
    'output/hourly_fraud_analysis.csv',
    index=True
)

print("\nHourly fraud analysis exported successfully!")

# 19. Export Amount-Based Fraud Analysis

amount_fraud_analysis = amount_fraud_analysis.reset_index()

amount_fraud_analysis.columns = [
    'Amount_Range',
    'Fraud_Percentage'
]

amount_fraud_analysis.to_csv(
    'output/amount_fraud_analysis.csv',
    index=False
)

print("\nAmount-based fraud analysis exported successfully!")

# 20. Export Correlation Analysis

correlation_summary = fraud_correlation.drop(
    'Class'
).sort_values(
    key=abs,
    ascending=False
).reset_index()

correlation_summary.columns = [
    'Feature',
    'Correlation_with_Fraud'
]

correlation_summary.to_csv(
    'output/correlation_analysis.csv',
    index=False
)

print("\nCorrelation analysis exported successfully!")