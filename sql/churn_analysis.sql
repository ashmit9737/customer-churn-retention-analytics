-- Customer Churn Prediction and Retention Analytics
-- SQL exploration queries
-- Table assumed: customer_churn

-- 1. Table creation example
CREATE TABLE customer_churn (
    customer_id VARCHAR(20) PRIMARY KEY,
    gender VARCHAR(10),
    senior_citizen INTEGER,
    partner VARCHAR(5),
    dependents VARCHAR(5),
    tenure_months INTEGER,
    phone_service VARCHAR(5),
    internet_service VARCHAR(20),
    contract_type VARCHAR(30),
    paperless_billing VARCHAR(5),
    payment_method VARCHAR(30),
    monthly_charges DECIMAL(10, 2),
    total_charges DECIMAL(10, 2),
    num_service_calls INTEGER,
    avg_monthly_usage_gb DECIMAL(10, 2),
    late_payments_last_year INTEGER,
    satisfaction_score INTEGER,
    churn INTEGER
);

-- 2. Overall customer count and churn rate
SELECT
    COUNT(*) AS total_customers,
    SUM(churn) AS churned_customers,
    ROUND(100.0 * AVG(churn), 2) AS churn_rate_percent
FROM customer_churn;

-- 3. Churn rate by contract type
SELECT
    contract_type,
    COUNT(*) AS customers,
    SUM(churn) AS churned_customers,
    ROUND(100.0 * AVG(churn), 2) AS churn_rate_percent
FROM customer_churn
GROUP BY contract_type
ORDER BY churn_rate_percent DESC;

-- 4. Churn rate by payment method
SELECT
    payment_method,
    COUNT(*) AS customers,
    ROUND(AVG(monthly_charges), 2) AS avg_monthly_charges,
    ROUND(100.0 * AVG(churn), 2) AS churn_rate_percent
FROM customer_churn
GROUP BY payment_method
ORDER BY churn_rate_percent DESC;

-- 5. Churn by tenure band
SELECT
    CASE
        WHEN tenure_months <= 12 THEN '0-12 months'
        WHEN tenure_months <= 24 THEN '13-24 months'
        WHEN tenure_months <= 48 THEN '25-48 months'
        ELSE '49+ months'
    END AS tenure_band,
    COUNT(*) AS customers,
    ROUND(AVG(monthly_charges), 2) AS avg_monthly_charges,
    ROUND(100.0 * AVG(churn), 2) AS churn_rate_percent
FROM customer_churn
GROUP BY
    CASE
        WHEN tenure_months <= 12 THEN '0-12 months'
        WHEN tenure_months <= 24 THEN '13-24 months'
        WHEN tenure_months <= 48 THEN '25-48 months'
        ELSE '49+ months'
    END
ORDER BY churn_rate_percent DESC;

-- 6. Service issues and churn
SELECT
    num_service_calls,
    COUNT(*) AS customers,
    ROUND(AVG(satisfaction_score), 2) AS avg_satisfaction_score,
    ROUND(100.0 * AVG(churn), 2) AS churn_rate_percent
FROM customer_churn
GROUP BY num_service_calls
ORDER BY num_service_calls;

-- 7. High-value churned customers
SELECT
    customer_id,
    tenure_months,
    contract_type,
    monthly_charges,
    total_charges,
    num_service_calls,
    satisfaction_score
FROM customer_churn
WHERE churn = 1
  AND monthly_charges >= 90
ORDER BY monthly_charges DESC, total_charges DESC;

-- 8. Potential high-risk customers using business rules before ML scoring
SELECT
    customer_id,
    contract_type,
    tenure_months,
    monthly_charges,
    num_service_calls,
    late_payments_last_year,
    satisfaction_score,
    CASE
        WHEN num_service_calls >= 4 OR satisfaction_score <= 2 THEN 'Service recovery outreach'
        WHEN late_payments_last_year >= 3 THEN 'Billing assistance outreach'
        WHEN contract_type = 'Month-to-month' THEN 'Annual-contract incentive'
        ELSE 'Customer success check-in'
    END AS suggested_action
FROM customer_churn
WHERE contract_type = 'Month-to-month'
   OR num_service_calls >= 4
   OR late_payments_last_year >= 3
   OR satisfaction_score <= 2
ORDER BY monthly_charges DESC;
