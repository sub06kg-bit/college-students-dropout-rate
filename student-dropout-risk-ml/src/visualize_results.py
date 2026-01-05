# src/visualize_results.py

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, auc
from sklearn.preprocessing import label_binarize


# =========================================================
# 1. CONFUSION MATRIX (UNCHANGED – ALREADY CORRECT)
# =========================================================
def plot_confusion_matrix(model, X_test, y_test, title, filename):
    Path(filename).parent.mkdir(parents=True, exist_ok=True)

    disp = ConfusionMatrixDisplay.from_estimator(
        model,
        X_test,
        y_test,
        display_labels=["Low", "Medium", "High"],
        cmap="Blues"
    )
    disp.ax_.set_title(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()


# =========================================================
# 2. MULTICLASS ROC CURVES (FIXED – ONE-vs-REST)
# =========================================================
def plot_roc_curves(models, X_test, y_test, filename):
    """
    Multiclass ROC using One-vs-Rest strategy
    """
    Path(filename).parent.mkdir(parents=True, exist_ok=True)

    classes = np.unique(y_test)
    y_test_bin = label_binarize(y_test, classes=classes)

    plt.figure(figsize=(8, 6))

    for model_name, model in models.items():
        if not hasattr(model, "predict_proba"):
            continue

        y_score = model.predict_proba(X_test)

        for i, cls in enumerate(classes):
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
            roc_auc = auc(fpr, tpr)

            plt.plot(
                fpr,
                tpr,
                lw=1.5,
                label=f"{model_name} – Class {cls} (AUC={roc_auc:.2f})"
            )

    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Multiclass ROC Curves (One-vs-Rest)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()


# =========================================================
# 3. FEATURE IMPORTANCE (XGBoost / Tree Models ONLY)
# =========================================================
def plot_feature_importance(model, feature_names, filename, top_n=15):
    Path(filename).parent.mkdir(parents=True, exist_ok=True)

    if not hasattr(model, "feature_importances_"):
        print("Feature importance not supported for this model.")
        return

    importances = model.feature_importances_
    indices = np.argsort(importances)[-top_n:]

    plt.figure(figsize=(8, 6))
    plt.barh(
        [feature_names[i] for i in indices],
        importances[indices]
    )
    plt.xlabel("Importance Score")
    plt.title("Top Feature Importances (XGBoost)")
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()
