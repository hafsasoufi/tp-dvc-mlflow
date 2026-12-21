from pathlib import Path
import joblib
import yaml
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
TARGET = "income"


def main():
    with (ROOT / "params.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["preprocess"]

    raw_path = ROOT / "data" / "raw" / "adult.csv"
    df = pd.read_csv(raw_path)

    if cfg.get("drop_missing", True):
        df = df.replace("?", pd.NA).dropna()
    if cfg.get("drop_duplicates", True):
        df = df.drop_duplicates()

    # Normalize label whitespace and map the two labels to stable binary values.
    df[TARGET] = df[TARGET].astype(str).str.strip().str.rstrip(".")
    df = df[df[TARGET].isin([">50K", "<=50K"])].copy()
    df[TARGET] = df[TARGET].map({"<=50K": 0, ">50K": 1}).astype(int)

    numeric_cols = df.drop(columns=[TARGET]).select_dtypes(include="number").columns.tolist()
    categorical_cols = [c for c in df.columns if c not in numeric_cols + [TARGET]]

    transformers = []
    if numeric_cols:
        if cfg.get("normalize_numeric", True):
            transformers.append(("num", StandardScaler(), numeric_cols))
        else:
            from sklearn.preprocessing import FunctionTransformer
            transformers.append(("num", FunctionTransformer(), numeric_cols))
    if categorical_cols:
        if cfg.get("categorical_encoding", "onehot") != "onehot":
            raise ValueError("Seul categorical_encoding='onehot' est pris en charge.")
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    X = preprocessor.fit_transform(df.drop(columns=[TARGET]))
    feature_names = preprocessor.get_feature_names_out()
    processed = pd.DataFrame(X, columns=feature_names)
    processed[TARGET] = df[TARGET].to_numpy()

    out_dir = ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    processed.to_csv(out_dir / "adult.csv", index=False)
    joblib.dump(preprocessor, out_dir / "preprocessor.joblib")
    print(f"Prétraitement terminé : {len(processed)} lignes, {len(feature_names)} variables encodées.")


if __name__ == "__main__":
    main()
