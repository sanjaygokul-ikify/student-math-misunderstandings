"""Generate synthetic student math misconception dataset."""
import numpy as np
import pandas as pd
import os

np.random.seed(42)
N = 3000

SUBJECTS = ["Algebra", "Geometry", "Arithmetic", "Statistics", "Trigonometry"]
TOPICS = {
    "Algebra":       ["linear equations", "quadratic equations", "inequalities", "polynomials", "factoring"],
    "Geometry":      ["area", "perimeter", "angles", "triangles", "circles"],
    "Arithmetic":    ["fractions", "decimals", "percentages", "ratios", "integers"],
    "Statistics":    ["mean", "median", "mode", "probability", "distributions"],
    "Trigonometry":  ["sin/cos/tan", "identities", "graphs", "inverse functions", "radians"],
}
MISCONCEPTIONS = [
    "sign_error", "order_of_ops", "fraction_confusion", "variable_isolation",
    "decimal_shift", "formula_misremember", "unit_confusion", "rounding_error",
]
DIFFICULTY = ["easy", "medium", "hard"]

# Misconception affinities per subject (probability weights)
SUBJECT_MISCONCEPTION_WEIGHTS = {
    "Algebra":      [0.25, 0.10, 0.15, 0.25, 0.05, 0.10, 0.05, 0.05],
    "Geometry":     [0.10, 0.10, 0.10, 0.05, 0.05, 0.20, 0.25, 0.15],
    "Arithmetic":   [0.15, 0.20, 0.25, 0.05, 0.15, 0.05, 0.05, 0.10],
    "Statistics":   [0.05, 0.15, 0.10, 0.05, 0.15, 0.15, 0.10, 0.25],
    "Trigonometry": [0.15, 0.10, 0.05, 0.15, 0.10, 0.25, 0.10, 0.10],
}


def generate():
    os.makedirs("data", exist_ok=True)
    rows = []
    for i in range(N):
        subject    = np.random.choice(SUBJECTS)
        topic      = np.random.choice(TOPICS[subject])
        difficulty = np.random.choice(DIFFICULTY, p=[0.3, 0.5, 0.2])
        weights    = SUBJECT_MISCONCEPTION_WEIGHTS[subject]
        # Harder questions → more formula misremember / order_of_ops errors
        if difficulty == "hard":
            weights = [w * 1.1 if i in [1, 5] else w for i, w in enumerate(weights)]
        weights = np.array(weights)
        weights /= weights.sum()
        misconception = np.random.choice(MISCONCEPTIONS, p=weights)

        rows.append({
            "question_id":      i + 1,
            "subject":          subject,
            "topic":            topic,
            "difficulty":       difficulty,
            "num_distractors":  np.random.randint(3, 5),
            "student_grade":    np.random.randint(6, 13),
            "attempts":         np.random.randint(1, 4),
            "time_spent_sec":   int(np.random.normal(120, 60)),
            "hint_used":        np.random.choice([0, 1], p=[0.7, 0.3]),
            "misconception":    misconception,
        })

    df = pd.DataFrame(rows)
    df["time_spent_sec"] = df["time_spent_sec"].clip(10, 600)
    df.to_csv("data/student_responses.csv", index=False)
    print(f"Generated {len(df)} samples → data/student_responses.csv")
    print(df["misconception"].value_counts())


if __name__ == "__main__":
    generate()
