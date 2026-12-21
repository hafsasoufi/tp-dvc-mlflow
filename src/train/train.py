from pathlib import Path
import json
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
TARGET = "income"


def main() -> None:
    with (ROOT / "params.yaml").open(encoding="utf-8") as f:
        params = yaml.safe_load(f)

    train_df = pd.read_csv(ROOT / "data" / "splits" / "train.csv")
    val_df = pd.read_csv(ROOT / "data" / "splits" / "val.csv")
    X_train, y_train = train_df.drop(columns=TARGET), train_df[TARGET].astype(int)
    X_val, y_val = val_df.drop(columns=TARGET), val_df[TARGET].astype(int)

    cat_cols = X_train.select_dtypes(include=["object"]).columns.tolist()
    num_cols = X_train.select_dtypes(include=["number"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, num_cols),
        ("categorical", categorical_pipeline, cat_cols),
    ])

    cfg = params["model"]
    classifier = RandomForestClassifier(
        n_estimators=int(cfg["n_estimators"]),
        max_depth=None if cfg.get("max_depth") is None else int(cfg["max_depth"]),
        min_samples_split=int(cfg.get("min_samples_split", 2)),
        min_samples_leaf=int(cfg.get("min_samples_leaf", 1)),
        class_weight=cfg.get("class_weight", "balanced"),
        random_state=int(params["seed"]),
        n_jobs=-1,
    )
    pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])

    tracking_dir = (ROOT / params["training"]["tracking_uri"]).resolve()
    tracking_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_dir.as_uri())
    mlflow.set_experiment(params["training"]["experiment_name"])

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)

    with mlflow.start_run() as run:
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_val)
        probabilities = pipeline.predict_proba(X_val)[:, 1]
        metrics = {
            "accuracy": float(accuracy_score(y_val, predictions)),
            "precision": float(precision_score(y_val, predictions, zero_division=0)),
            "recall": float(recall_score(y_val, predictions, zero_division=0)),
            "f1": float(f1_score(y_val, predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_val, probabilities)),
        }
        mlflow.log_params({
            "seed": params["seed"],
            **{k: v for k, v in cfg.items() if v is not None},
            "train_rows": len(train_df),
            "validation_rows": len(val_df),
        })
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipeline, artifact_path="model")

        model_path = ROOT / "models" / "model.joblib"
        joblib.dump(pipeline, model_path)
        metrics_path = ROOT / "reports" / "metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        report_path = ROOT / "reports" / "classification_report.txt"
        report_path.write_text(classification_report(y_val, predictions), encoding="utf-8")

        mlflow.log_artifact(str(metrics_path))
        mlflow.log_artifact(str(report_path))
        print("[train] Run ID :", run.info.run_id)
        print("[train] Métriques validation :", json.dumps(metrics, indent=2))
        print("[train] Modèle :", model_path)


if __name__ == "__main__":
    main()
