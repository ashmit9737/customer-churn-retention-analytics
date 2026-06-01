from __future__ import annotations

import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.config import (
    BEST_MODEL_PATH,
    CLASSIFICATION_REPORT_PATH,
    DATA_PATH,
    FIGURES_DIR,
    METRICS_PATH,
    MODELS_DIR,
    REPORTS_DIR,
)
from src.data_utils import get_transformed_feature_names, load_churn_data, split_features_target, train_test_split_churn
from src.modeling import build_model_pipelines, evaluate_classifier


def save_confusion_matrix(model, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Retained", "Churned"])
    display.plot(values_format="d")
    plt.title("Random Forest Confusion Matrix")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrix_random_forest.png", dpi=160)
    plt.close()


def save_feature_importance(model) -> None:
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["model"]
    feature_names = get_transformed_feature_names(preprocessor)
    importance = pd.Series(classifier.feature_importances_, index=feature_names).sort_values(ascending=False).head(15)

    plt.figure(figsize=(9, 6))
    importance.sort_values().plot(kind="barh")
    plt.title("Top 15 Random Forest Feature Importances")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_importance_random_forest.png", dpi=160)
    plt.close()


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_churn_data(DATA_PATH)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split_churn(X, y)

    pipelines = build_model_pipelines(X_train)
    metrics = []

    for model_name, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)
        metrics.append(evaluate_classifier(model_name, pipeline, X_test, y_test))

    metrics_df = pd.DataFrame(metrics).sort_values("f1_score", ascending=False)
    metrics_df.to_csv(METRICS_PATH, index=False)

    best_model_name = metrics_df.iloc[0]["model"]
    best_model = pipelines[best_model_name]

    # For portfolio consistency, save Random Forest artifacts when available.
    final_model = pipelines.get("Random Forest", best_model)
    final_model.fit(X_train, y_train)
    joblib.dump(final_model, BEST_MODEL_PATH)

    y_pred = final_model.predict(X_test)
    report = classification_report(y_test, y_pred, target_names=["Retained", "Churned"])
    CLASSIFICATION_REPORT_PATH.write_text(
        f"Best model by F1-score: {best_model_name}\n"
        f"Saved production-style model: Random Forest\n\n"
        f"{report}",
        encoding="utf-8",
    )

    save_confusion_matrix(final_model, X_test, y_test)
    save_feature_importance(final_model)

    print("Model metrics:")
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Metrics saved to: {METRICS_PATH}")
    print(f"Model saved to: {BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()
