"""
Predict the likely misconception behind a student's wrong answer.

Usage:
    python predict.py --subject Algebra --topic "linear equations" --difficulty medium \
                      --grade 9 --attempts 2 --time_spent 90 --hint_used 0
    python predict.py --interactive
"""

import argparse
import pandas as pd
import numpy as np
import joblib

from data.preprocess import preprocess

MISCONCEPTION_EXPLANATIONS = {
    "sign_error":          "Student incorrectly handles negative signs during operations.",
    "order_of_ops":        "Student applies BODMAS/PEMDAS in the wrong order.",
    "fraction_confusion":  "Student confuses numerator and denominator roles.",
    "variable_isolation":  "Student makes an error when moving variables across the equation.",
    "decimal_shift":       "Student misplaces the decimal point during multiplication/division.",
    "formula_misremember": "Student recalls a formula incorrectly or incompletely.",
    "unit_confusion":      "Student mixes different units without converting.",
    "rounding_error":      "Student rounds prematurely or to the wrong precision.",
}

REMEDIATION = {
    "sign_error":          "Revisit integer operations. Practice sign rules with number lines.",
    "order_of_ops":        "Drill BODMAS with brackets, then indices, then division/multiplication, then addition/subtraction.",
    "fraction_confusion":  "Use visual fraction models. Practice equivalent fractions.",
    "variable_isolation":  "Revisit balance-scale model of equations. Practice one-step then two-step equations.",
    "decimal_shift":       "Revisit place value. Use grid multiplication to track decimal places.",
    "formula_misremember": "Create a formula sheet. Practice deriving formulas from first principles.",
    "unit_confusion":      "Always label units at each step. Practice unit conversion chains.",
    "rounding_error":      "Clarify when to round. Practice rounding to significant figures vs decimal places.",
}


def load_artifacts():
    try:
        model     = joblib.load("model/best_model.pkl")
        artifacts = joblib.load("model/artifacts.pkl")
        return model, artifacts
    except FileNotFoundError:
        print("No model found. Run: python main.py first.")
        exit(1)


def predict_single(row_dict, model, artifacts):
    df = pd.DataFrame([row_dict])
    X, _ = preprocess(df, fit=False, artifacts=artifacts)
    pred  = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    class_names = artifacts["target_encoder"].classes_
    label = class_names[pred]
    top3  = sorted(zip(class_names, proba), key=lambda x: -x[1])[:3]
    return label, top3


def interactive(model, artifacts):
    SUBJECTS = ["Algebra", "Geometry", "Arithmetic", "Statistics", "Trigonometry"]
    print("\n" + "=" * 55)
    print("  Misconception Predictor — Interactive")
    print("=" * 55)

    subject    = input(f"Subject ({'/'.join(SUBJECTS)}): ").strip().capitalize() or "Algebra"
    topic      = input("Topic (e.g. 'linear equations'): ").strip() or "linear equations"
    difficulty = input("Difficulty (easy/medium/hard): ").strip() or "medium"
    grade      = int(input("Student grade (6-12): ").strip() or "9")
    attempts   = int(input("Number of attempts: ").strip() or "2")
    time_spent = int(input("Time spent (seconds): ").strip() or "90")
    hint_used  = int(input("Hint used? (0/1): ").strip() or "0")

    row = {
        "subject": subject, "topic": topic, "difficulty": difficulty,
        "num_distractors": 4, "student_grade": grade, "attempts": attempts,
        "time_spent_sec": time_spent, "hint_used": hint_used,
    }

    label, top3 = predict_single(row, model, artifacts)

    print("\n" + "=" * 55)
    print(f"  Most Likely Misconception: {label.upper()}")
    print("=" * 55)
    print(f"  Explanation : {MISCONCEPTION_EXPLANATIONS[label]}")
    print(f"  Remediation : {REMEDIATION[label]}")
    print("\n  Top 3 predictions:")
    for name, prob in top3:
        bar = "█" * int(prob * 30)
        print(f"    {name:25s} {bar} {prob*100:.1f}%")
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interactive",  action="store_true")
    parser.add_argument("--subject",      type=str,   default="Algebra")
    parser.add_argument("--topic",        type=str,   default="linear equations")
    parser.add_argument("--difficulty",   type=str,   default="medium")
    parser.add_argument("--grade",        type=int,   default=9)
    parser.add_argument("--attempts",     type=int,   default=2)
    parser.add_argument("--time_spent",   type=int,   default=90)
    parser.add_argument("--hint_used",    type=int,   default=0)
    args = parser.parse_args()

    model, artifacts = load_artifacts()

    if args.interactive:
        interactive(model, artifacts)
    else:
        row = {
            "subject": args.subject, "topic": args.topic, "difficulty": args.difficulty,
            "num_distractors": 4, "student_grade": args.grade,
            "attempts": args.attempts, "time_spent_sec": args.time_spent,
            "hint_used": args.hint_used,
        }
        label, top3 = predict_single(row, model, artifacts)
        print(f"\nPredicted Misconception : {label}")
        print(f"Explanation             : {MISCONCEPTION_EXPLANATIONS[label]}")
        print(f"Remediation             : {REMEDIATION[label]}")
        print("\nTop 3:")
        for name, prob in top3:
            print(f"  {name:25s} {prob*100:.1f}%")


if __name__ == "__main__":
    main()
