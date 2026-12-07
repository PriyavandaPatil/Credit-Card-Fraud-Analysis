# Credit Card Fraud Analysis

An exploratory data analysis project focused on identifying fraudulent credit card transactions using Python, Pandas, NumPy, Matplotlib, Seaborn, and Power BI.

## Project Overview

The objective of this project is to analyse credit card transactions, understand fraudulent transaction patterns, compare legitimate and fraudulent transactions, and present key findings through an interactive Power BI dashboard.

## Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Power BI

## Dataset Information

- Total Transactions: 284,807
- Legitimate Transactions: 284,315
- Fraudulent Transactions: 492
- Total Features: 31

The dataset contains transaction details, anonymised features (V1–V28), transaction amount, time, and class labels.

**Class labels:**
- 0 – Legitimate transaction
- 1 – Fraudulent transaction

## Analysis Performed

1. Dataset overview and statistical summary
2. Legitimate vs. fraudulent transaction distribution
3. Missing value analysis
4. Duplicate record analysis
5. Transaction amount comparison
6. Time-based fraud analysis
7. Hourly fraud percentage analysis
8. Fraud percentage by transaction amount range
9. Correlation analysis
10. Top 10 features correlated with fraud

## Key Findings

- The dataset contains 492 fraudulent transactions out of 284,807 transactions.
- Fraudulent transactions represent approximately 0.17% of all transactions.
- No missing values were found.
- The dataset contains 1,081 duplicate records.
- The highest number of fraudulent transactions occurred at 2 AM.
- The highest fraud percentage among the analysed amount ranges was observed in the 500–1000 range.
- V14 and V17 showed strong negative correlations with the fraud class.

*Note: Correlation does not imply causation. V1–V28 are anonymised features.*

## Project Structure

```text
Credit-Card-Fraud-Analysis/
│
├── dataset/
├── output/
│   ├── transaction_summary.csv
│   ├── hourly_fraud_analysis.csv
│   ├── amount_fraud_analysis.csv
│   └── correlation_analysis.csv
│
├── visualizations/
│   ├── fraud_distribution.png
│   ├── average_transaction_amount.png
│   ├── amount_distribution_boxplot.png
│   ├── fraud_by_hour.png
│   ├── amount_distribution_histogram.png
│   ├── correlation_heatmap.png
│   └── top_10_fraud_correlations.png
│
├── main.py
└── README.md
```

## Power BI Dashboard

### Dashboard Preview

![Credit Card Fraud Analysis Dashboard](dashboard/dashboard_screenshot.png)

The Power BI dashboard presents:
- Total transactions
- Fraudulent transactions
- Fraud percentage
- Fraud vs. legitimate transaction distribution
- Fraud trends by hour
- Fraud percentage by transaction amount
- Features correlated with fraud

## How to Run the Project

1. Clone or download this repository.
2. Install the required Python libraries.
3. Download the dataset and place `creditcard.csv` inside the `dataset` folder.
4. Run `main.py` using PyCharm or another Python IDE.

## Conclusion

This project helped me practise data analysis using Python libraries and Power BI. It provided insights into transaction patterns, class imbalance, and features associated with fraudulent transactions.

---

Created as a Data Analyst portfolio project.
