from __future__ import annotations

import pandas as pd


def assign_risk_segment(probability: float) -> str:
    """Map churn probability to a retention-priority segment."""
    if probability >= 0.75:
        return "Critical Risk"
    if probability >= 0.60:
        return "High Risk"
    if probability >= 0.40:
        return "Medium Risk"
    return "Low Risk"


def recommend_intervention(row: pd.Series) -> str:
    """Recommend a retention action based on customer behavior and risk factors."""
    if row["num_service_calls"] >= 4 or row["satisfaction_score"] <= 2:
        return "Priority support follow-up and service-quality resolution"
    if row["late_payments_last_year"] >= 3:
        return "Billing assistance, payment reminder, or flexible payment plan"
    if row["contract_type"] == "Month-to-month":
        return "Offer loyalty discount or annual-contract incentive"
    if row["avg_monthly_usage_gb"] < 60:
        return "Product education and usage coaching campaign"
    if row["monthly_charges"] >= 90:
        return "Review pricing plan and offer value-based bundle"
    return "Customer success outreach and satisfaction check-in"


def create_retention_recommendations(df: pd.DataFrame, probability_column: str = "churn_probability") -> pd.DataFrame:
    """Create churn risk segments and intervention recommendations."""
    output = df.copy()
    output["risk_segment"] = output[probability_column].apply(assign_risk_segment)
    output["recommended_intervention"] = output.apply(recommend_intervention, axis=1)
    output["estimated_monthly_revenue_at_risk"] = output["monthly_charges"] * output[probability_column]
    return output
