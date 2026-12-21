from pathlib import Path
import yaml
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
TARGET = "income"


def main():
    with (ROOT / "params.yaml").open(encoding="utf-8") as f:
        params = yaml.safe_load(f)
    cfg = params["split"]
    seed = int(params["seed"])

    ratios = [float(cfg["train_ratio"]), float(cfg["val_ratio"]), float(cfg["test_ratio"])]
    if abs(sum(ratios) - 1.0) > 1e-8:
        raise ValueError("train_ratio + val_ratio + test_ratio doit être égal à 1.")

    df = pd.read_csv(ROOT / "data" / "processed" / "adult.csv")
    stratify = df[TARGET] if cfg.get("stratify", True) else None
    train_df, temp_df = train_test_split(
        df, train_size=ratios[0], random_state=seed, stratify=stratify
    )

    # Split remaining 30% into validation/test while preserving requested proportions.
    relative_test = ratios[2] / (ratios[1] + ratios[2])
    temp_stratify = temp_df[TARGET] if cfg.get("stratify", True) else None
    val_df, test_df = train_test_split(
        temp_df, test_size=relative_test, random_state=seed, stratify=temp_stratify
    )

    out = ROOT / "data" / "splits"
    out.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out / "train.csv", index=False)
    val_df.to_csv(out / "val.csv", index=False)
    test_df.to_csv(out / "test.csv", index=False)
    print(f"Train={len(train_df)} | Validation={len(val_df)} | Test={len(test_df)}")


if __name__ == "__main__":
    main()
