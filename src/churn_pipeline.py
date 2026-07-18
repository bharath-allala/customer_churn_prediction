"""
End-to-End Customer Churn Prediction Pipeline
================================================
Steps: Load -> Clean -> Feature Engineer -> Split -> Preprocess ->
       Train (multiple models) -> Evaluate -> Select best -> Save artifact
"""

import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

RANDOM_STATE = 42
DATA_PATH = "/mnt/project/CustomerChurnRecords.csv"
OUT_DIR = Path("/home/claude/churn_pipeline/artifacts")
OUT_DIR.mkdir(exist_ok=True)


def load_data(path):
    df = pd.read_csv(path)
    return df


def clean_and_engineer(df):
    df = df.copy()

    # Drop identifier columns that carry no predictive signal
    drop_cols = ["RowNumber", "CustomerId", "Surname"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # --- Feature engineering ---
    # Balance-to-salary ratio: captures financial exposure relative to income
    df["BalanceSalaryRatio"] = df["Balance"] / (df["EstimatedSalary"] + 1)

    # Zero-balance flag: many churn datasets show zero-balance accounts behave differently
    df["HasZeroBalance"] = (df["Balance"] == 0).astype(int)

    # Age bucket: churn risk is famously non-linear with age (mid-40s-50s at higher risk)
    df["AgeGroup"] = pd.cut(
        df["Age"], bins=[17, 30, 40, 50, 60, 100],
        labels=["18-30", "31-40", "41-50", "51-60", "60+"]
    ).astype(str)

    # Tenure-to-age ratio: how long as a customer relative to their age (loyalty proxy)
    df["TenureByAge"] = df["Tenure"] / (df["Age"] + 1)

    # Products-per-tenure-year (engagement intensity)
    df["ProductsPerTenure"] = df["NumOfProducts"] / (df["Tenure"] + 1)

    return df


def build_preprocessor(numeric_features, categorical_features):
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore", drop="if_binary")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )
    return preprocessor


def get_models():
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=10, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            random_state=RANDOM_STATE
        ),
    }


def evaluate_model(name, pipe, X_test, y_test):
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    metrics = {
        "model": name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    }
    cm = confusion_matrix(y_test, y_pred).tolist()
    return metrics, cm, y_pred, y_proba


def run_experiment(df, target_col, feature_leak_cols, label):
    """
    label: a tag to distinguish 'with_complain' vs 'realistic' experiment runs
    feature_leak_cols: columns to EXCLUDE (e.g. leakage columns)
    """
    print(f"\n{'='*60}\nEXPERIMENT: {label}\n{'='*60}")

    X = df.drop(columns=[target_col] + feature_leak_cols)
    y = df[target_col]

    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor(numeric_features, categorical_features)
    results = []
    fitted_pipes = {}

    for name, model in get_models().items():
        pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)

        # 5-fold CV on training set for a stability check
        cv_scores = cross_val_score(
            pipe, X_train, y_train, cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
            scoring="roc_auc"
        )

        metrics, cm, y_pred, y_proba = evaluate_model(name, pipe, X_test, y_test)
        metrics["cv_roc_auc_mean"] = round(cv_scores.mean(), 4)
        metrics["cv_roc_auc_std"] = round(cv_scores.std(), 4)

        results.append(metrics)
        fitted_pipes[name] = pipe

        print(f"\n--- {name} ---")
        for k, v in metrics.items():
            if k != "model":
                print(f"  {k}: {v}")
        print(f"  Confusion Matrix: {cm}")

    results_df = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
    best_name = results_df.iloc[0]["model"]
    best_pipe = fitted_pipes[best_name]

    print(f"\n>>> Best model for '{label}': {best_name} (ROC-AUC={results_df.iloc[0]['roc_auc']})")

    return {
        "label": label,
        "results_df": results_df,
        "best_name": best_name,
        "best_pipe": best_pipe,
        "X_test": X_test,
        "y_test": y_test,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
    }


def main():
    df_raw = load_data(DATA_PATH)
    df = clean_and_engineer(df_raw)

    # EXPERIMENT A: "Complain" included -- shown for transparency, but this
    # column is near-perfect leakage (see write-up). Not the deployment model.
    exp_leak = run_experiment(
        df, target_col="Exited", feature_leak_cols=[], label="with_complain_LEAKAGE"
    )

    # EXPERIMENT B: realistic / deployable model -- drop "Complain" since in
    # production a complaint is often logged at/around the same time as churn,
    # so it wouldn't be available as a genuine PREDICTIVE signal ahead of time.
    exp_real = run_experiment(
        df, target_col="Exited", feature_leak_cols=["Complain"], label="realistic_deployable"
    )

    # Save the realistic/deployable pipeline -- this is the one meant for production use
    joblib.dump(exp_real["best_pipe"], OUT_DIR / "churn_model_pipeline.joblib")

    # Save comparison tables
    exp_leak["results_df"].to_csv(OUT_DIR / "results_with_complain.csv", index=False)
    exp_real["results_df"].to_csv(OUT_DIR / "results_realistic.csv", index=False)

    # Save a small metadata file
    meta = {
        "chosen_model": exp_real["best_name"],
        "features_used": exp_real["numeric_features"] + exp_real["categorical_features"],
        "excluded_leakage_column": "Complain",
        "target": "Exited",
        "test_roc_auc": float(
            exp_real["results_df"].iloc[0]["roc_auc"]
        ),
    }
    with open(OUT_DIR / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("\nSaved artifacts to:", OUT_DIR)
    return exp_leak, exp_real


if __name__ == "__main__":
    main()
