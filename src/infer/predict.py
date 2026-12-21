from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "model.joblib"


def main() -> None:
    if not MODEL_PATH.exists():
        raise SystemExit("Modèle introuvable. Exécutez d'abord : dvc repro")

    model = joblib.load(MODEL_PATH)
    test_path = ROOT / "data" / "splits" / "test.csv"
    sample = pd.read_csv(test_path).drop(columns=["income"]).head(1)
    prediction = int(model.predict(sample)[0])
    print("Prédiction :", ">50K" if prediction == 1 else "<=50K")


if __name__ == "__main__":
    main()
