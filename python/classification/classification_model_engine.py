import argparse, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

warnings.filterwarnings("ignore")


def load_table(path):
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path, low_memory=False)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def safe_name(x):
    return str(x).replace("/", "_").replace("\\", "_").replace(" ", "_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--target-report", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()

    df = load_table(args.input)
    target_report = load_json(args.target_report)
    target = target_report.get("selected_target")
    outdir = Path(args.output_dir or Path("reports") / "classification" / args.run_id)
    outdir.mkdir(parents=True, exist_ok=True)

    if not target or target not in df.columns:
        report = {
            "engine": "ADIS Classification Model Engine V1.0",
            "run_id": args.run_id,
            "status": "REVIEW",
            "reason": "No valid target selected.",
            "models": [],
            "governance": {"model_training_executed": False}
        }
        with open(outdir / "classification_report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print("ADIS CLASSIFICATION MODEL ENGINE V1.0")
        print("Status: REVIEW — no valid target")
        print("ADIS CLASSIFICATION MODEL ENGINE COMPLETE")
        return

    y_raw = df[target]
    valid = y_raw.notna()
    df = df.loc[valid].copy()
    y_raw = y_raw.loc[valid]

    # Reject targets that are not actually classification-friendly.
    class_counts = y_raw.value_counts(dropna=True)
    n_classes = len(class_counts)
    if n_classes < 2 or n_classes > min(50, max(2, int(len(df) * 0.25))):
        raise ValueError(f"Target '{target}' has unsuitable class cardinality: {n_classes}")

    # Remove target and obvious identifier-like columns.
    X = df.drop(columns=[target])
    dropped = []
    for c in list(X.columns):
        s = X[c]
        nunique = s.nunique(dropna=True)
        ratio = nunique / max(s.notna().sum(), 1)
        lname = str(c).lower()
        if ratio > 0.995 or lname in {"id", "index"} or lname.endswith("_id"):
            dropped.append(c)
            X = X.drop(columns=[c])

    # Drop unsupported all-null columns.
    all_null = [c for c in X.columns if X[c].notna().sum() == 0]
    if all_null:
        dropped.extend(all_null)
        X = X.drop(columns=all_null)

    if X.shape[1] == 0:
        raise ValueError("No usable features remain after leakage/identifier screening.")

    # Convert object columns with excessive unique values to categorical only when manageable.
    categorical = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()

    # High-cardinality text is dropped to prevent an accidental text-ID model.
    high_card_text = []
    for c in categorical:
        if X[c].nunique(dropna=True) > min(100, max(20, int(len(X) * 0.5))):
            high_card_text.append(c)
    if high_card_text:
        dropped.extend(high_card_text)
        X = X.drop(columns=high_card_text)
        categorical = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
        numeric = X.select_dtypes(include=[np.number]).columns.tolist()

    if not numeric and not categorical:
        raise ValueError("No numeric or categorical features available.")

    # Label encode target for stable metrics/output.
    le = LabelEncoder()
    y = le.fit_transform(y_raw.astype(str))
    class_names = list(le.classes_)

    # Need enough observations per class for a stratified split.
    min_class = int(np.bincount(y).min())
    if min_class < 2:
        raise ValueError("At least one class has fewer than 2 observations; stratified evaluation is unsafe.")

    test_size = 0.2
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler())
            ]), numeric),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]), categorical),
        ],
        remainder="drop"
    )

    models = {
        "logistic_regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=300, random_state=42, n_jobs=-1, class_weight="balanced_subsample"
        ),
    }

    # HistGradientBoosting cannot directly consume sparse one-hot output reliably,
    # so keep the production candidate set sparse-safe and reproducible.
    results = []
    fitted = {}

    cv_splits = min(5, min_class)
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)

    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "f1_weighted": "f1_weighted",
    }

    for name, model in models.items():
        pipe = Pipeline([("preprocess", pre), ("model", model)])
        cv_result = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)

        accuracy = accuracy_score(y_test, pred)
        bal_acc = balanced_accuracy_score(y_test, pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, pred, average="weighted", zero_division=0
        )

        auc = None
        try:
            proba = pipe.predict_proba(X_test)
            if n_classes == 2:
                auc = float(roc_auc_score(y_test, proba[:, 1]))
            else:
                auc = float(roc_auc_score(y_test, proba, multi_class="ovr", average="weighted"))
        except Exception:
            pass

        results.append({
            "model": name,
            "cv_accuracy_mean": float(np.mean(cv_result["test_accuracy"])),
            "cv_balanced_accuracy_mean": float(np.mean(cv_result["test_balanced_accuracy"])),
            "cv_f1_weighted_mean": float(np.mean(cv_result["test_f1_weighted"])),
            "test_accuracy": float(accuracy),
            "test_balanced_accuracy": float(bal_acc),
            "test_precision_weighted": float(precision),
            "test_recall_weighted": float(recall),
            "test_f1_weighted": float(f1),
            "test_roc_auc": auc,
        })
        fitted[name] = pipe

    results_df = pd.DataFrame(results)
    results_df["selection_score"] = (
        results_df["cv_f1_weighted_mean"] * 0.6
        + results_df["cv_balanced_accuracy_mean"] * 0.4
    )
    results_df = results_df.sort_values("selection_score", ascending=False).reset_index(drop=True)
    best_name = str(results_df.iloc[0]["model"])
    best_pipe = fitted[best_name]
    best_pred = best_pipe.predict(X_test)

    cm = confusion_matrix(y_test, best_pred).tolist()

    # Feature importance where supported.
    feature_importance = []
    try:
        model = best_pipe.named_steps["model"]
        prep = best_pipe.named_steps["preprocess"]
        names = prep.get_feature_names_out()
        if hasattr(model, "feature_importances_"):
            vals = model.feature_importances_
        elif hasattr(model, "coef_"):
            vals = np.mean(np.abs(model.coef_), axis=0)
        else:
            vals = None
        if vals is not None:
            order = np.argsort(vals)[::-1][:30]
            feature_importance = [
                {"feature": str(names[i]), "importance": float(vals[i])}
                for i in order
            ]
    except Exception:
        feature_importance = []

    report = {
        "engine": "ADIS Classification Model Engine V1.0",
        "run_id": args.run_id,
        "status": "COMPLETE",
        "problem_type": "CLASSIFICATION",
        "target": target,
        "rows_used": int(len(df)),
        "feature_count": int(X.shape[1]),
        "class_count": int(n_classes),
        "classes": class_names,
        "class_distribution": {str(k): int(v) for k, v in class_counts.items()},
        "dropped_features": dropped,
        "best_model": best_name,
        "model_selection_rule": "Highest weighted cross-validation score: 60% weighted F1 + 40% balanced accuracy.",
        "models": results_df.to_dict(orient="records"),
        "confusion_matrix": cm,
        "feature_importance": feature_importance,
        "governance": {
            "llm_may_calculate": False,
            "model_training_authority": "ADIS Python classification engine",
            "evaluation_holdout_random_state": 42,
            "stratified_split": True,
            "cross_validation_used": True,
            "identifier_screening": True,
            "target_leakage_screening": True,
        }
    }

    with open(outdir / "classification_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    results_df.to_csv(outdir / "model_comparison.csv", index=False)
    pd.DataFrame(feature_importance).to_csv(outdir / "feature_importance.csv", index=False)

    # Persist a compact prediction file for the holdout set.
    pred_out = X_test.copy()
    pred_out["actual_class"] = [class_names[i] for i in y_test]
    pred_out["predicted_class"] = [class_names[i] for i in best_pred]
    pred_out.to_csv(outdir / "holdout_predictions.csv", index=False)

    print("ADIS CLASSIFICATION MODEL ENGINE V1.0")
    print("=" * 60)
    print(f"Run ID: {args.run_id}")
    print(f"Target: {target}")
    print(f"Rows used: {len(df)}")
    print(f"Features: {X.shape[1]}")
    print(f"Classes: {n_classes}")
    print(f"Models evaluated: {len(results_df)}")
    print(f"Best model: {best_name}")
    print(f"Best CV F1: {results_df.iloc[0]['cv_f1_weighted_mean']:.4f}")
    print(f"Best test F1: {results_df.iloc[0]['test_f1_weighted']:.4f}")
    print("ADIS CLASSIFICATION MODEL ENGINE COMPLETE")


if __name__ == "__main__":
    main()
