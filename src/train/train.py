import json
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
TARGET = "income"


def main():
    with (ROOT / "params.yaml").open(encoding="utf-8") as f:
        params = yaml.safe_load(f)
    train_df = pd.read_csv(ROOT / "data" / "splits" / "train.csv")
    val_df = pd.read_csv(ROOT / "data" / "splits" / "val.csv")

    X_train, y_train = train_df.drop(columns=[TARGET]), train_df[TARGET]
    X_val, y_val = val_df.drop(columns=[TARGET]), val_df[TARGET]

    cfg = params["model"]
    model = RandomForestClassifier(
        n_estimators=int(cfg["n_estimators"]),
        max_depth=int(cfg["max_depth"]) if cfg.get("max_depth") is not None else None,
        random_state=int(cfg.get("random_state", params["seed"])),
        n_jobs=-1,
        class_weight="balanced",
    )

    tracking_path = (ROOT / params["training"]["tracking_uri"]).resolve()
    mlflow.set_tracking_uri(tracking_path.as_uri())
    mlflow.set_experiment(params["training"]["experiment_name"])

    with mlflow.start_run():
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        proba = model.predict_proba(X_val)[:, 1]
        metrics = {
            "accuracy": float(accuracy_score(y_val, pred)),
            "precision": float(precision_score(y_val, pred, zero_division=0)),
            "recall": float(recall_score(y_val, pred, zero_division=0)),
            "f1": float(f1_score(y_val, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_val, proba)),
        }
        mlflow.log_params({**cfg, "seed": params["seed"]})
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="model")

        model_dir = ROOT / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_dir / "model.joblib")

        report_dir = ROOT / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print("Métriques validation :", metrics)


if __name__ == "__main__":
    main()
