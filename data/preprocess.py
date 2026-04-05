import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os

CAT_COLS = ["subject", "topic", "difficulty"]
NUM_COLS = ["num_distractors", "student_grade", "attempts", "time_spent_sec", "hint_used"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["time_per_attempt"]    = df["time_spent_sec"] / df["attempts"].clip(1)
    df["is_hard"]             = (df["difficulty"] == "hard").astype(int)
    df["high_grade_student"]  = (df["student_grade"] >= 10).astype(int)
    df["used_many_attempts"]  = (df["attempts"] >= 3).astype(int)
    return df


def preprocess(df: pd.DataFrame, fit=True, artifacts=None):
    df = engineer_features(df)
    extra_num = ["time_per_attempt", "is_hard", "high_grade_student", "used_many_attempts"]
    all_num = NUM_COLS + extra_num

    if fit:
        artifacts = {"encoders": {}}
        for col in CAT_COLS:
            le = LabelEncoder()
            df[col + "_enc"] = le.fit_transform(df[col])
            artifacts["encoders"][col] = le

        feature_cols = all_num + [c + "_enc" for c in CAT_COLS]
        scaler = StandardScaler()
        X = scaler.fit_transform(df[feature_cols])
        artifacts["scaler"]       = scaler
        artifacts["feature_cols"] = feature_cols

        os.makedirs("model", exist_ok=True)
        joblib.dump(artifacts, "model/artifacts.pkl")
    else:
        for col in CAT_COLS:
            le = artifacts["encoders"][col]
            df[col + "_enc"] = df[col].map(
                lambda x, le=le: le.transform([x])[0] if x in le.classes_ else 0
            )
        feature_cols = artifacts["feature_cols"]
        X = artifacts["scaler"].transform(df[feature_cols])

    return X, artifacts


def load_and_split(csv_path):
    df = pd.read_csv(csv_path)
    X, artifacts = preprocess(df)

    le_target = LabelEncoder()
    y = le_target.fit_transform(df["misconception"])
    artifacts["target_encoder"] = le_target
    joblib.dump(artifacts, "model/artifacts.pkl")

    X_tr, X_v, y_tr, y_v = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    return X_tr, X_v, y_tr, y_v, artifacts, le_target.classes_.tolist()
