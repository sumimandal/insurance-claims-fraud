# Which Insurance Claims Should Be Checked for Fraud?

An insurer cannot investigate every claim. This project tests whether machine learning can pick out likely fraud better than a simple rule, using 1,000 motor insurance claims.

## The answer

**Start with major damage claims.** 61% of them were reported as fraud, compared with 7% to 13% at other severity levels. Four machine learning models did no better than this rule.

![Bar chart of fraud rate by incident severity](fraud-rate-by-severity.png)

## Results

On 200 test claims, including 49 frauds:

| Approach | Claims flagged | Frauds found | False alarms | Precision | Recall |
|---|---|---|---|---|---|
| Rule: check major damage | 69 | 33 | 36 | 0.478 | 0.673 |
| Random Forest | 69 | 33 | 36 | 0.478 | 0.673 |
| AdaBoost | 69 | 33 | 36 | 0.478 | 0.673 |
| SVC | 69 | 33 | 36 | 0.478 | 0.673 |
| Logistic Regression | 69 | 33 | 36 | 0.478 | 0.673 |

All four models flagged the same claims as the rule.

**If the insurer could check only 50 of the 200 claims:**

| Approach | Frauds found |
|---|---|
| Any 50 claims (expected) | 12 |
| Any 50 major damage claims (expected) | 24 |
| The four models | 20 to 26 |

## Why recall alone is misleading

In an earlier version, I tuned the models for recall only. The SVC scored 96%, but it did this by flagging 895 of the 1,000 claims. This version balances frauds found against false alarms.

## Method

1. Explore fraud rates by incident severity
2. Encode the categories and keep 20% of claims aside for testing
3. Scale the features and balance the classes with SMOTE
4. Tune four models with 5-fold cross-validation, using the F1-score
5. Compare the models with the simple rule

## Limitations

- The test set has only 49 frauds, so small differences may be due to chance.
- "Reported as fraud" may not include every real fraud.
- Checking only major damage claims misses about a third of frauds, so some random checks would still be needed.

## Files

- [`insurance-claims-fraud.ipynb`](insurance-claims-fraud.ipynb): code and results
- [`Claims.csv`](Claims.csv): the dataset, with 1,000 claims and 21 columns

To run the notebook, keep both files in the same folder.

## Tools

Python, pandas, scikit-learn, imbalanced-learn, Matplotlib

## Author

Sumi Mandal
