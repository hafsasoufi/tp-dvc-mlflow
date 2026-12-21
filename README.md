# TP DVC + MLflow — Adult Income

Projet de classification binaire utilisant le dataset **Adult Income** de l'UCI Machine Learning Repository. L'objectif est de prédire si le revenu annuel est `>50K` ou `<=50K`.

## Structure

```text
tp-dvc-mlflow/
├── params.yaml
├── dvc.yaml
├── pyproject.toml
├── src/
│   ├── data/
│   │   ├── download.py
│   │   ├── preprocess.py
│   │   └── split.py
│   ├── train/train.py
│   └── infer/predict.py
├── data/{raw,processed,splits}/
├── models/
├── reports/
└── mlruns/
```

## Installation — Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

## Initialiser Git et DVC

À faire une seule fois dans le dossier du projet :

```powershell
git init
dvc init
```

## Exécuter le pipeline

```powershell
dvc repro
```

Le téléchargement du dataset est une étape manuelle suivie par DVC avec un fichier `.dvc`. Le pipeline exécute ensuite le preprocessing/encodage → split train/validation/test → entraînement et évaluation.

## Télécharger et suivre le dataset brut avec DVC

Télécharger le dataset, puis créer son fichier de suivi DVC :

```powershell
python src/data/download.py
dvc add data/raw/adult.csv
git add -A
git commit -m "Track raw Adult dataset with DVC"
```

Le dataset est suivi par `data/raw/adult.csv.dvc` ; le CSV lui-même reste dans le cache DVC et n'est pas ajouté directement à Git. Le stage `preprocess` dépend de ce fichier suivi.

Après l'initialisation de Git et DVC, le pipeline peut être exécuté avec :

```powershell
dvc repro
```

## MLflow UI

```powershell
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

Puis ouvrir http://127.0.0.1:5000.

## Prédiction

```powershell
python src/infer/predict.py
```

Le script utilise un exemple intégré. Pour un nouvel individu, modifier les valeurs de l'exemple dans `predict.py`.

## Commandes utiles

```powershell
dvc status
dvc dag
dvc metrics show
dvc repro
```

Modifiez `params.yaml` pour tester d'autres paramètres. DVC recalculera les étapes affectées.
