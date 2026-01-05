# src/evaluate_models.py

import pandas as pd
from .train_models import train_all_models
from .visualize_results import (
    plot_confusion_matrix,
    plot_roc_curves,
    plot_feature_importance
)
from .config import FIGURES_DIR

def main():
    models, X_test, y_test, feature_names = train_all_models()

    # Confusion Matrix (already working)
    plot_confusion_matrix(
        models["XGBoost"],
        X_test,
        y_test,
        save_path=f"{FIGURES_DIR}/confusion_matrix.png"
    )

    # ✅ Multiclass ROC (FIXED)
    plot_roc_curves(
        models,
        X_test,
        y_test,
        save_path=f"{FIGURES_DIR}/roc_curves.png"
    )

    # ✅ Feature Importance (XGBoost)
    plot_feature_importance(
        models["XGBoost"],
        feature_names,
        save_path=f"{FIGURES_DIR}/feature_importance.png"
    )

if __name__ == "__main__":
    main()

