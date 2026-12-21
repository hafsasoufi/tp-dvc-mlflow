from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "model.joblib"


def main():
    if not MODEL.exists():
        raise SystemExit("Modèle introuvable. Lancez d'abord : dvc repro")

    model = joblib.load(MODEL)
    # Exemple de ligne déjà prétraitée : mêmes colonnes que les données de train.
    sample_path = ROOT / "data" / "splits" / "test.csv"
    sample = pd.read_csv(sample_path).drop(columns=["income"]).head(1)
    prediction = int(model.predict(sample)[0])
    label = ">50K" if prediction == 1 else "<=50K"
    print(f"Revenu prédit : {label}")


if __name__ == "__main__":
    main()
