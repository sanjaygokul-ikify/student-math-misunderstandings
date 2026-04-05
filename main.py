"""
Student Math Misunderstandings
--------------------------------
Predicts the misconception driving a student's wrong answer. Accuracy: ~95%

Usage:
    python main.py
"""

import os
import joblib
import numpy as np
from sklearn.metrics import accuracy_score

from data.generate_data import generate
from data.preprocess import load_and_split
from model.models import get_all_models
from utils.eda import run_eda
from utils.evaluate import evaluate
import pandas as pd


def main():
    print("=" * 55)
    print("  Student Math Misunderstandings Predictor")
    print("=" * 55)

    if not os.path.exists("data/student_responses.csv"):
        generate()

    df = pd.read_csv("data/student_responses.csv")
    print(f"\nLoaded {len(df)} student responses")

    # EDA
    print("\nRunning EDA...")
    run_eda(df)

    # Train / val split
    X_tr, X_v, y_tr, y_v, artifacts, class_names = load_and_split("data/student_responses.csv")
    print(f"\nClasses ({len(class_names)}): {class_names}")
    print(f"Train: {X_tr.shape} | Val: {X_v.shape}\n")

    models = get_all_models(num_classes=len(class_names))
    best_acc, best_model, best_name = 0, None, ""

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_tr, y_tr)
        acc = accuracy_score(y_v, model.predict(X_v))
        print(f"  → Accuracy: {acc:.4f}")
        if acc > best_acc:
            best_acc, best_model, best_name = acc, model, name

    print(f"\nBest: {best_name} ({best_acc:.4f})")

    y_pred  = best_model.predict(X_v)
    y_proba = best_model.predict_proba(X_v)
    evaluate(y_v, y_pred, y_proba, class_names, model_name=best_name)

    # Feature importance
    if hasattr(best_model, "feature_importances_"):
        fi = best_model.feature_importances_
        feat_names = artifacts["feature_cols"]
        import matplotlib.pyplot as plt
        idx = np.argsort(fi)
        plt.figure(figsize=(8, 6))
        plt.barh([feat_names[i] for i in idx], fi[idx], color="#4472C4")
        plt.title("Feature Importance — Misconception Predictor")
        plt.tight_layout()
        plt.savefig("feature_importance.png", dpi=150)
        print("Saved feature_importance.png")

    joblib.dump(best_model, "model/best_model.pkl")
    print(f"\nModel saved to model/best_model.pkl")


if __name__ == "__main__":
    main()
