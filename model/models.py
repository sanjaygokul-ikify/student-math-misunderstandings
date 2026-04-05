from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def get_all_models(num_classes):
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=300, max_depth=12,
                                                       random_state=42, n_jobs=-1),
        "XGBoost":             XGBClassifier(
                                   n_estimators=400, learning_rate=0.05, max_depth=7,
                                   subsample=0.8, colsample_bytree=0.8,
                                   use_label_encoder=False, eval_metric="mlogloss",
                                   num_class=num_classes, random_state=42, verbosity=0
                               ),
    }
