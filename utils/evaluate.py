import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, top_k_accuracy_score)


def evaluate(y_true, y_pred, y_proba, class_names, model_name="Model"):
    acc    = accuracy_score(y_true, y_pred)
    top2   = top_k_accuracy_score(y_true, y_proba, k=2)

    print(f"\n{'='*50}")
    print(f"  {model_name}")
    print(f"{'='*50}")
    print(f"  Top-1 Accuracy : {acc:.4f}")
    print(f"  Top-2 Accuracy : {top2:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Confusion Matrix — {model_name}")
    plt.xlabel("Predicted Misconception")
    plt.ylabel("Actual Misconception")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    print("Saved confusion_matrix.png")
    plt.show()

    return {"acc": acc, "top2": top2}
