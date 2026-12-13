"""
Train and evaluate the heart-disease risk model.

Run once:   python train_model.py
Creates:    heart_model.joblib   (fitted sklearn Pipeline)
            model_report.json    (metrics, curves, coefficients, feature ranges)

Dataset: Cleveland heart-disease data (303 patients, 13 clinical features),
         stored in data/heart.csv.

IMPORTANT - label coding in this CSV
------------------------------------
In this version of the dataset the column `target` is INVERTED relative to what
most people assume: target = 1 means "NO heart disease", target = 0 means
"heart disease present" (age, exang, oldpeak, ca, sex are all NEGATIVELY
correlated with it).  We therefore define  disease = 1 - target  so that the
model's positive class is really "heart disease".
"""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
SEED = 42

FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CATEGORICAL = ["cp", "restecg", "slope", "thal"]      # one-hot encoded
BINARY = ["sex", "fbs", "exang"]                      # passed through as 0/1


def load_clean_data(path="data/heart.csv"):
    df = pd.read_csv(path)
    n0 = len(df)
    df = df.drop_duplicates()
    df = df[(df["thal"] != 0) & (df["ca"] <= 3)]       # 0 / 4 are missing-value codes
    df = df.reset_index(drop=True)
    df["disease"] = 1 - df["target"]                   # fix inverted label
    print(f"Rows: {n0} -> {len(df)} after cleaning; disease prevalence {df.disease.mean():.1%}")
    return df


def make_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("bin", "passthrough", BINARY),
    ])


def make_pipeline(clf):
    return Pipeline([("prep", make_preprocessor()), ("clf", clf)])


def main():
    df = load_clean_data()
    X, y = df[FEATURES], df["disease"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    candidates = {
        "Logistic Regression": make_pipeline(LogisticRegression(C=0.3, max_iter=2000)),
        "Random Forest": make_pipeline(RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                              random_state=SEED)),
        "Gradient Boosting": make_pipeline(GradientBoostingClassifier(n_estimators=100, max_depth=2,
                                                                      learning_rate=0.05, random_state=SEED)),
        "SVM (RBF)": make_pipeline(SVC(C=1.0, probability=True, random_state=SEED)),
        "Stacking Ensemble": make_pipeline(StackingClassifier(
            estimators=[("rf", RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=SEED)),
                        ("gb", GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.05,
                                                          random_state=SEED)),
                        ("svc", SVC(probability=True, random_state=SEED))],
            final_estimator=LogisticRegression(max_iter=2000), cv=5)),
    }

    # ---- 1. compare models with repeated 5-fold CV on the TRAINING split only ----
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    comparison = {}
    for name, pipe in candidates.items():
        s = cross_validate(pipe, X_tr, y_tr, cv=cv, n_jobs=-1,
                           scoring=["accuracy", "roc_auc", "f1", "recall", "precision"])
        comparison[name] = {k: float(np.mean(s[f"test_{k}"])) for k in
                            ["accuracy", "roc_auc", "f1", "recall", "precision"]}
        comparison[name]["roc_auc_std"] = float(np.std(s["test_roc_auc"]))
        print(f"{name:20s} CV acc {comparison[name]['accuracy']:.3f}  AUC {comparison[name]['roc_auc']:.3f}")

    # ---- 2. tune Logistic Regression (interpretable, explains each prediction) ----
    grid = GridSearchCV(make_pipeline(LogisticRegression(max_iter=2000)),
                        {"clf__C": [0.03, 0.1, 0.3, 1, 3, 10]}, scoring="roc_auc",
                        cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    grid.fit(X_tr, y_tr)
    best_C = grid.best_params_["clf__C"]
    print("Best C for Logistic Regression:", best_C)

    # Final model: tuned Logistic Regression.  Chosen over the more complex models only if it is
    # within 0.01 AUC of the best (it is simpler, calibrated and explainable per patient).
    best_name = max(comparison, key=lambda k: comparison[k]["roc_auc"])
    lr_auc = comparison["Logistic Regression"]["roc_auc"]
    final_name = "Logistic Regression" if comparison[best_name]["roc_auc"] - lr_auc < 0.01 else best_name
    final = grid.best_estimator_ if final_name == "Logistic Regression" else candidates[final_name]
    final.fit(X_tr, y_tr)

    # ---- 3. honest evaluation on the untouched hold-out test set ----
    proba = final.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    fpr, tpr, _ = roc_curve(y_te, proba)
    test = {
        "accuracy": accuracy_score(y_te, pred), "precision": precision_score(y_te, pred),
        "recall_sensitivity": recall_score(y_te, pred), "specificity": tn / (tn + fp),
        "f1": f1_score(y_te, pred), "roc_auc": roc_auc_score(y_te, proba),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n_test": int(len(y_te)),
    }
    print({k: round(v, 3) for k, v in test.items() if isinstance(v, float)}, test["confusion_matrix"])

    # ---- 4. refit on ALL cleaned data for the deployed model ----
    if final_name == "Logistic Regression":
        deploy = make_pipeline(LogisticRegression(C=best_C, max_iter=2000))
    else:
        deploy = candidates[final_name]
    deploy.fit(X, y)
    joblib.dump(deploy, "heart_model.joblib")

    # coefficients for the explanation chart (only for LR)
    coef_info = None
    if final_name == "Logistic Regression":
        names = deploy.named_steps["prep"].get_feature_names_out().tolist()
        coef_info = dict(zip(names, deploy.named_steps["clf"].coef_[0].round(4).tolist()))

    report = {
        "final_model": final_name, "best_C": best_C if final_name == "Logistic Regression" else None,
        "n_samples": int(len(df)), "prevalence": float(y.mean()),
        "test_metrics": test, "cv_comparison": comparison,
        "roc_curve": {"fpr": fpr.round(4).tolist(), "tpr": tpr.round(4).tolist()},
        "coefficients": coef_info,
        "feature_order": FEATURES,
        "model_version": f"{final_name.lower().replace(' ', '-')}-v2",
    }
    with open("model_report.json", "w") as f:
        json.dump(report, f, indent=2, default=float)
    print("Saved heart_model.joblib and model_report.json  (final model:", final_name + ")")


if __name__ == "__main__":
    main()
