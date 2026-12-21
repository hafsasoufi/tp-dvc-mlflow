from pathlib import Path
import yaml
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week",
    "native_country", "income",
]


def main() -> None:
    with (ROOT / "params.yaml").open(encoding="utf-8") as f:
        params = yaml.safe_load(f)

    output = ROOT / "data" / "raw" / params["dataset"]["raw_filename"]
    output.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        params["dataset"]["url"],
        header=None,
        names=COLUMNS,
        skipinitialspace=True,
        na_values=["?", " ?"],
        skip_blank_lines=True,
    )
    df = df.dropna(how="all")
    df.to_csv(output, index=False)
    print(f"[download] Fichier : {output}")
    print(f"[download] Dimensions : {df.shape}")


if __name__ == "__main__":
    main()
