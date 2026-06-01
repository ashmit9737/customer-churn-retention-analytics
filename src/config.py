from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = ROOT_DIR / "models"

DATA_PATH = DATA_DIR / "customer_churn.csv"
BEST_MODEL_PATH = MODELS_DIR / "churn_random_forest_pipeline.joblib"
METRICS_PATH = REPORTS_DIR / "model_metrics.csv"
CLASSIFICATION_REPORT_PATH = REPORTS_DIR / "classification_report.txt"
HIGH_RISK_CUSTOMERS_PATH = REPORTS_DIR / "high_risk_customers.csv"
RETENTION_RECOMMENDATIONS_PATH = REPORTS_DIR / "retention_recommendations.csv"

TARGET_COLUMN = "churn"
ID_COLUMN = "customer_id"
RANDOM_STATE = 42
TEST_SIZE = 0.25
