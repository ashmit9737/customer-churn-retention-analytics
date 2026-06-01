from __future__ import annotations

import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.config import BEST_MODEL_PATH, DATA_PATH, HIGH_RISK_CUSTOMERS_PATH, RETENTION_RECOMMENDATIONS_PATH, REPORTS_DIR
from src.data_utils import get_feature_columns, load_churn_data
from src.retention import create_retention_recommendations


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_churn_data(DATA_PATH)
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {BEST_MODEL_PATH}. Run scripts/03_train_models.py first."
        )

    model = joblib.load(BEST_MODEL_PATH)
    X = df[get_feature_columns(df)]
    churn_probability = model.predict_proba(X)[:, 1]

    scored_df = df.copy()
    scored_df["churn_probability"] = churn_probability.round(4)
    recommendations = create_retention_recommendations(scored_df)
    recommendations = recommendations.sort_values(
        ["churn_probability", "monthly_charges"], ascending=[False, False]
    )

    high_risk = recommendations[recommendations["risk_segment"].isin(["Critical Risk", "High Risk"])]

    recommendations.to_csv(RETENTION_RECOMMENDATIONS_PATH, index=False)
    high_risk.to_csv(HIGH_RISK_CUSTOMERS_PATH, index=False)

    print(f"Retention recommendations saved to: {RETENTION_RECOMMENDATIONS_PATH}")
    print(f"High-risk customers saved to: {HIGH_RISK_CUSTOMERS_PATH}")
    print(f"High-risk customer count: {len(high_risk):,}")


if __name__ == "__main__":
    main()
