from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.config import DATA_DIR, DATA_PATH, RANDOM_STATE


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def generate_customer_churn_data(n_customers: int = 5000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate a realistic synthetic customer churn dataset."""
    rng = np.random.default_rng(seed)

    customer_id = [f"CUST-{i:05d}" for i in range(1, n_customers + 1)]
    gender = rng.choice(["Female", "Male"], size=n_customers, p=[0.50, 0.50])
    senior_citizen = rng.choice([0, 1], size=n_customers, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=n_customers, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], size=n_customers, p=[0.30, 0.70])

    tenure_months = rng.integers(1, 73, size=n_customers)
    phone_service = rng.choice(["Yes", "No"], size=n_customers, p=[0.91, 0.09])
    internet_service = rng.choice(["DSL", "Fiber optic", "No"], size=n_customers, p=[0.36, 0.46, 0.18])
    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_customers,
        p=[0.55, 0.25, 0.20],
    )
    paperless_billing = rng.choice(["Yes", "No"], size=n_customers, p=[0.59, 0.41])
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n_customers,
        p=[0.34, 0.18, 0.24, 0.24],
    )

    monthly_base = 22
    monthly_base += np.where(phone_service == "Yes", 12, 0)
    monthly_base += np.where(internet_service == "DSL", 28, 0)
    monthly_base += np.where(internet_service == "Fiber optic", 47, 0)
    monthly_base += np.where(contract_type == "Month-to-month", 8, -4)
    monthly_charges = np.clip(monthly_base + rng.normal(0, 9, size=n_customers), 18, 125).round(2)

    total_charges = np.clip(
        monthly_charges * tenure_months * rng.normal(1.0, 0.08, size=n_customers),
        0,
        None,
    ).round(2)

    service_call_lambda = (
        0.6
        + np.where(internet_service == "Fiber optic", 0.45, 0)
        + np.where(contract_type == "Month-to-month", 0.35, 0)
        + np.where(monthly_charges > 85, 0.35, 0)
    )
    num_service_calls = rng.poisson(service_call_lambda).clip(0, 8)

    usage_base = np.where(internet_service == "No", 0, np.where(internet_service == "DSL", 95, 180))
    avg_monthly_usage_gb = np.clip(
        usage_base + rng.normal(0, 45, size=n_customers) + np.where(contract_type == "Two year", 20, 0),
        0,
        500,
    ).round(1)

    late_payment_lambda = (
        0.35
        + np.where(payment_method == "Electronic check", 0.40, 0)
        + np.where(contract_type == "Month-to-month", 0.20, 0)
        + np.where(senior_citizen == 1, 0.15, 0)
    )
    late_payments_last_year = rng.poisson(late_payment_lambda).clip(0, 7)

    satisfaction_raw = (
        4.1
        - 0.35 * num_service_calls
        - 0.22 * late_payments_last_year
        - np.where(monthly_charges > 90, 0.25, 0)
        + np.where(contract_type == "Two year", 0.20, 0)
        + rng.normal(0, 0.65, size=n_customers)
    )
    satisfaction_score = np.clip(np.rint(satisfaction_raw), 1, 5).astype(int)

    logit = (
        -1.10
        + 1.05 * (contract_type == "Month-to-month")
        - 0.45 * (contract_type == "One year")
        - 0.90 * (contract_type == "Two year")
        + 0.45 * (internet_service == "Fiber optic")
        + 0.36 * (payment_method == "Electronic check")
        + 0.30 * (paperless_billing == "Yes")
        + 0.28 * senior_citizen
        - 0.045 * tenure_months
        + 0.025 * (monthly_charges - 70)
        + 0.30 * num_service_calls
        + 0.34 * late_payments_last_year
        - 0.65 * (satisfaction_score - 3)
        - 0.0015 * avg_monthly_usage_gb
        + rng.normal(0, 0.55, size=n_customers)
    )
    churn_probability = sigmoid(logit)
    churn = rng.binomial(1, churn_probability)

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "gender": gender,
            "senior_citizen": senior_citizen,
            "partner": partner,
            "dependents": dependents,
            "tenure_months": tenure_months,
            "phone_service": phone_service,
            "internet_service": internet_service,
            "contract_type": contract_type,
            "paperless_billing": paperless_billing,
            "payment_method": payment_method,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "num_service_calls": num_service_calls,
            "avg_monthly_usage_gb": avg_monthly_usage_gb,
            "late_payments_last_year": late_payments_last_year,
            "satisfaction_score": satisfaction_score,
            "churn": churn,
        }
    )

    return df


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_customer_churn_data()
    df.to_csv(DATA_PATH, index=False)
    churn_rate = df["churn"].mean()
    print(f"Dataset saved to: {DATA_PATH}")
    print(f"Rows: {len(df):,}")
    print(f"Churn rate: {churn_rate:.2%}")


if __name__ == "__main__":
    main()
