from pathlib import Path
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    with (ROOT / "params.yaml").open(encoding="utf-8") as f:
        params = yaml.safe_load(f)

    seed = int(params["seed"])
    cfg = params["split"]
    train_ratio = float(cfg["train_ratio"])
    val_ratio = float(cfg["val_ratio"])
    test_ratio = float(cfg["test_ratio"])
    stratify = bool(cfg.get("stratify", True))

    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"Les ratios doivent totaliser 1.0, reçu : {total}")
    if min(train_ratio, val_ratio, test_ratio) <= 0:
        raise ValueError("Chaque ratio doit être strictement positif.")

    input_path = ROOT / "data" / "processed" / "adult_clean.csv"
    df = pd.read_csv(input_path)
    if "income" not in df.columns:
        raise ValueError("Colonne cible 'income' introuvable.")

    X = df.drop(columns="income")
    y = df["income"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=(val_ratio + test_ratio),
        random_state=seed, stratify=y if stratify else None,
    )
    test_fraction_of_temp = test_ratio / (val_ratio + test_ratio)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=test_fraction_of_temp,
        random_state=seed, stratify=y_temp if stratify else None,
    )

    output_dir = ROOT / "data" / "splits"
    output_dir.mkdir(parents=True, exist_ok=True)
    datasets = {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }
    for name, (features, target) in datasets.items():
        result = features.copy()
        result["income"] = target.to_numpy()
        result.to_csv(output_dir / f"{name}.csv", index=False)
        print(f"[split] {name}: {result.shape}, distribution={result['income'].value_counts(normalize=True).round(3).to_dict()}")

    print("[split] Découpage terminé : train 70%, validation 15%, test 15%.")


if __name__ == "__main__":
    main()
