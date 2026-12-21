from pathlib import Path
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    with (ROOT / "params.yaml").open(encoding="utf-8") as f:
        params = yaml.safe_load(f)

    raw_path = ROOT / "data" / "raw" / params["dataset"]["raw_filename"]
    out_path = ROOT / "data" / "processed" / "adult_clean.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not raw_path.exists():
        raise FileNotFoundError(f"Dataset absent : {raw_path}. Lancez le stage download.")

    df = pd.read_csv(raw_path)
    print(f"[preprocess] Dimensions initiales : {df.shape}")

    # Normaliser les espaces, puis convertir les '?' en valeurs manquantes.
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].str.strip()
    df.replace(r"^\?$", np.nan, regex=True, inplace=True)

    if params["preprocess"].get("drop_duplicates", True):
        before = len(df)
        df = df.drop_duplicates()
        print(f"[preprocess] Doublons supprimés : {before - len(df)}")

    if params["preprocess"].get("drop_missing", True):
        before = len(df)
        df = df.dropna()
        print(f"[preprocess] Lignes incomplètes supprimées : {before - len(df)}")

    # La cible est harmonisée en 0/1. Le prétraitement numérique (scaler)
    # et l'encodage catégoriel seront appris dans le pipeline sur train seulement.
    df["income"] = (
        df["income"].astype(str).str.strip().str.rstrip(".").map({"<=50K": 0, ">50K": 1})
    )
    if df["income"].isna().any():
        bad = df.loc[df["income"].isna(), "income"].unique().tolist()
        raise ValueError(f"Valeurs inattendues dans la cible income : {bad}")

    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df.to_csv(out_path, index=False)

    print(f"[preprocess] Dimensions finales : {df.shape}")
    print(f"[preprocess] Cible (0=<=50K, 1=>50K) : {df['income'].value_counts().to_dict()}")
    print(f"[preprocess] Fichier sauvegardé : {out_path}")


if __name__ == "__main__":
    main()
