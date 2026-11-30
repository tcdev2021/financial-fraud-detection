# Financial Fraud Detection Using Machine Learning

A Python-based comparison of supervised fraud classification and unsupervised anomaly detection on highly imbalanced credit card transactions.

## Dataset

[Credit Card Fraud Detection (ULB/Worldline)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) contains 284,807 transactions with 492 fraud labels. After removing exact duplicate records, 283,726 transactions remain, including 473 frauds. The dataset is downloaded in the notebook and is not redistributed here.

## Methodology

- Exploratory analysis of class imbalance, transaction amounts and elapsed time.
- Stratified 70/15/15 train/validation/test split; standardization fitted on training data only.
- Class-weighted Logistic Regression, Random Forest and XGBoost; additional Logistic Regression with training-only SMOTE (0.1 ratio).
- Isolation Forest trained without labels.
- Validation Average Precision for model selection and validation F1 maximization for decision thresholds.
- Model-agnostic permutation SHAP using 100 training background samples and 500 validation samples.

## Test results

| Model | Precision | Recall | F1 | ROC-AUC | Average Precision |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.8615 | 0.7887 | 0.8235 | 0.9207 | 0.7861 |
| XGBoost | 0.8983 | 0.7465 | 0.8154 | 0.9655 | 0.7681 |
| Logistic Regression (SMOTE) | 0.7857 | 0.7746 | 0.7801 | 0.9640 | 0.7131 |
| Logistic Regression | 0.7971 | 0.7746 | 0.7857 | 0.9608 | 0.6811 |
| Isolation Forest | 0.2389 | 0.3803 | 0.2935 | 0.9583 | 0.2425 |

Random Forest was selected on validation AP (0.8584). It detected 56 of 71 test frauds, missed 15 and generated nine false alarms at a threshold of 0.16. XGBoost generated six false alarms but missed 18 frauds. SMOTE improved Logistic Regression AP but not F1. Isolation Forest illustrates why ROC-AUC alone is insufficient for this task.

![Model comparison](results/figures/model_comparison.png)

![Confusion matrix](results/figures/confusion_matrix.png)

## Explainability

V4, V14 and V17 had the highest mean absolute SHAP values in the sampled validation data. PCA anonymization prevents direct interpretation as financial attributes.

![SHAP summary](results/figures/shap_summary.png)

## Reproduce

Open `financial_fraud_detection.ipynb` in Google Colab and run the cells in order using a CPU runtime. Alternatively install dependencies with `pip install -r requirements.txt`; the notebook installation and download cells are Colab-specific. Seed 42 is used. Dependency versions are not pinned, so exact reproduction across environments is not guaranteed.

The `results/` directory contains five CSV files, seven figures and the serialized selected model, scaler, threshold and feature order. Only load pickle/joblib artifacts from trusted sources; compatible package versions are required.

## Limitations

One anonymized two-day dataset, one random split and fixed hyperparameters limit generalization. The thresholds are not optimized for financial costs, and scores are not necessarily calibrated probabilities. This is an experimental portfolio project, not a production fraud monitoring system. Temporal validation and repeated experiments are recommended.

## References

- [ULB Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- Chawla et al. (2002), [SMOTE](https://doi.org/10.1613/jair.953).
- Liu et al. (2008), [Isolation Forest](https://doi.org/10.1109/ICDM.2008.17).
- Lundberg and Lee (2017), [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874).

## Development note

AI assistance was used in developing the notebook and documentation. Reported metrics are from the supplied experimental run.
