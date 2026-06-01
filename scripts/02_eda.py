from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.config import DATA_PATH, FIGURES_DIR, REPORTS_DIR
from src.data_utils import load_churn_data


def save_churn_distribution(df: pd.DataFrame) -> None:
    counts = df["churn"].map({0: "Retained", 1: "Churned"}).value_counts().reindex(["Retained", "Churned"])
    plt.figure(figsize=(7, 5))
    counts.plot(kind="bar")
    plt.title("Customer Churn Distribution")
    plt.xlabel("Customer Status")
    plt.ylabel("Number of Customers")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "churn_distribution.png", dpi=160)
    plt.close()


def save_churn_by_contract(df: pd.DataFrame) -> None:
    churn_rate = df.groupby("contract_type")["churn"].mean().sort_values(ascending=False)
    plt.figure(figsize=(8, 5))
    churn_rate.plot(kind="bar")
    plt.title("Churn Rate by Contract Type")
    plt.xlabel("Contract Type")
    plt.ylabel("Churn Rate")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "churn_by_contract_type.png", dpi=160)
    plt.close()


def save_monthly_charges_boxplot(df: pd.DataFrame) -> None:
    retained = df.loc[df["churn"] == 0, "monthly_charges"]
    churned = df.loc[df["churn"] == 1, "monthly_charges"]
    plt.figure(figsize=(7, 5))
    try:
        plt.boxplot([retained, churned], tick_labels=["Retained", "Churned"])
    except TypeError:
        plt.boxplot([retained, churned], labels=["Retained", "Churned"])
    plt.title("Monthly Charges by Churn Status")
    plt.xlabel("Customer Status")
    plt.ylabel("Monthly Charges")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "monthly_charges_by_churn.png", dpi=160)
    plt.close()


def save_churn_by_service_calls(df: pd.DataFrame) -> None:
    service_call_summary = df.groupby("num_service_calls")["churn"].mean()
    plt.figure(figsize=(8, 5))
    service_call_summary.plot(kind="line", marker="o")
    plt.title("Churn Rate by Number of Service Calls")
    plt.xlabel("Number of Service Calls")
    plt.ylabel("Churn Rate")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "churn_by_service_calls.png", dpi=160)
    plt.close()


def write_eda_summary(df: pd.DataFrame) -> None:
    churn_rate = df["churn"].mean()
    contract_churn = df.groupby("contract_type")["churn"].mean().sort_values(ascending=False)
    payment_churn = df.groupby("payment_method")["churn"].mean().sort_values(ascending=False)
    service_call_churn = df.groupby("num_service_calls")["churn"].mean().sort_index()
    satisfaction_churn = df.groupby("satisfaction_score")["churn"].mean().sort_index()

    lines = [
        "Customer Churn EDA Summary",
        "==========================",
        f"Total customers: {len(df):,}",
        f"Overall churn rate: {churn_rate:.2%}",
        "",
        "Churn rate by contract type:",
        contract_churn.to_string(float_format=lambda x: f"{x:.2%}"),
        "",
        "Churn rate by payment method:",
        payment_churn.to_string(float_format=lambda x: f"{x:.2%}"),
        "",
        "Churn rate by number of service calls:",
        service_call_churn.to_string(float_format=lambda x: f"{x:.2%}"),
        "",
        "Churn rate by satisfaction score:",
        satisfaction_churn.to_string(float_format=lambda x: f"{x:.2%}"),
    ]
    (REPORTS_DIR / "eda_summary.txt").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_churn_data(DATA_PATH)
    save_churn_distribution(df)
    save_churn_by_contract(df)
    save_monthly_charges_boxplot(df)
    save_churn_by_service_calls(df)
    write_eda_summary(df)

    print(f"EDA summary saved to: {REPORTS_DIR / 'eda_summary.txt'}")
    print(f"Figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
