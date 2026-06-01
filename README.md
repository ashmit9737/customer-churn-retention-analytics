# Customer Churn Prediction and Retention Analytics

A machine learning and analytics project that predicts customer churn and turns model outputs into practical retention recommendations.

It includes synthetic customer data generation, exploratory data analysis, SQL analysis, model training, model evaluation, churn-risk segmentation, and targeted retention strategy recommendations.

## Project Objective

Customer churn is a major business problem for subscription and service-based companies. The goal of this project is to identify customers who are likely to leave and recommend targeted actions to improve retention.

The project answers questions such as:

- Which customer segments have the highest churn rate?
- Do tenure, billing behavior, usage patterns, service issues, and contract type affect churn?
- Which machine learning model performs best for churn prediction?
- Which customers should the retention team prioritize?
- What intervention should be recommended for each high-risk customer?

## Tools and Technologies

- Python
- SQL
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Logistic Regression
- Decision Tree
- Random Forest

## Repository Structure

```text
customer-churn-retention-analytics/
├── data/
│   └── customer_churn.csv
├── models/
│   └── churn_random_forest_pipeline.joblib
├── notebooks/
│   └── .gitkeep
├── reports/
│   ├── classification_report.txt
│   ├── eda_summary.txt
│   ├── high_risk_customers.csv
│   ├── model_metrics.csv
│   ├── retention_recommendations.csv
│   └── figures/
│       ├── churn_by_contract_type.png
│       ├── churn_by_service_calls.png
│       ├── churn_distribution.png
│       ├── confusion_matrix_random_forest.png
│       ├── feature_importance_random_forest.png
│       └── monthly_charges_by_churn.png
├── scripts/
│   ├── 01_generate_dataset.py
│   ├── 02_eda.py
│   ├── 03_train_models.py
│   └── 04_segment_high_risk_customers.py
├── sql/
│   └── churn_analysis.sql
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_utils.py
│   ├── modeling.py
│   └── retention.py
├── .gitignore
├── LICENSE
├── GITHUB_UPLOAD_GUIDE.md
├── requirements.txt
├── run_pipeline.py
└── README.md
```

## Dataset

The repository includes a synthetic dataset with customer-level records. The variables are designed to reflect realistic churn drivers commonly found in telecom, SaaS, and subscription businesses.

Key fields include:

| Column | Description |
|---|---|
| `customer_id` | Unique customer identifier |
| `gender` | Customer gender |
| `senior_citizen` | Whether the customer is a senior citizen |
| `partner` | Whether the customer has a partner |
| `dependents` | Whether the customer has dependents |
| `tenure_months` | Number of months as a customer |
| `phone_service` | Whether the customer has phone service |
| `internet_service` | Type of internet service |
| `contract_type` | Month-to-month, one-year, or two-year contract |
| `paperless_billing` | Whether paperless billing is enabled |
| `payment_method` | Customer payment method |
| `monthly_charges` | Monthly bill amount |
| `total_charges` | Total revenue generated from customer |
| `num_service_calls` | Number of service/support calls |
| `avg_monthly_usage_gb` | Average monthly usage in GB |
| `late_payments_last_year` | Count of late payments in the last year |
| `satisfaction_score` | Customer satisfaction score from 1 to 5 |
| `churn` | Target variable: 1 means churned, 0 means retained |

## Machine Learning Workflow

1. Generate or load customer churn dataset.
2. Perform exploratory data analysis.
3. Split data into training and test sets.
4. Preprocess numerical and categorical features.
5. Train three classification models:
   - Logistic Regression
   - Decision Tree
   - Random Forest
6. Evaluate each model using:
   - Accuracy
   - Precision
   - Recall
   - F1-score
   - Confusion matrix
7. Save the best model pipeline.
8. Score all customers and segment them by churn risk.
9. Generate retention recommendations.

