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


def main():
    with (ROOT / "params.yaml").open(encoding="utf-8") as f:
        params = yaml.safe_load(f)

    url = params["dataset"]["url"]
    filename = params["dataset"]["raw_filename"]
    output = ROOT / "data" / "raw" / filename
    output.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        url,
        header=None,
        names=COLUMNS,
        skipinitialspace=True,
        na_values=["?", " ?"],
    )
    # The UCI file may contain trailing blank lines; discard fully empty records.
    df = df.dropna(how="all")
    df.to_csv(output, index=False)
    print(f"Dataset téléchargé : {output} — {len(df)} lignes, {len(df.columns)} colonnes")


if __name__ == "__main__":
    main()
