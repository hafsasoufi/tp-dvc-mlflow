# TP DVC + MLflow — Adult Income

Projet de classification binaire à partir du dataset Adult Income (UCI). Le modèle prédit si le revenu est `>50K` (1) ou `<=50K` (0).

## 1. Structure

- `params.yaml` : paramètres du dataset, du nettoyage, du split et du modèle.
- `dvc.yaml` : pipeline reproductible (download → preprocess → split → train).
- `src/data/download.py` : téléchargement du dataset.
- `src/data/preprocess.py` : nettoyage et harmonisation de la cible.
- `src/data/split.py` : séparation stratifiée train/validation/test.
- `src/train/train.py` : pipeline sklearn, entraînement et suivi MLflow.
- `src/infer/predict.py` : exemple de prédiction.
- `reports/` : métriques et rapport de classification.
- `models/` : modèle sauvegardé.

## 2. Installation — Windows PowerShell

Depuis le dossier racine :

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

Si l'activation PowerShell est bloquée, vous pouvez lancer directement :
`\.venv\Scripts\python.exe -m pip install -e .`

## 3. Initialisation Git et DVC (une seule fois)

```powershell
git init
dvc init
```

Ne relancez pas `git init` ou `dvc init` si les dossiers `.git` et `.dvc` existent déjà.

## 4. Exécuter le pipeline complet

```powershell
dvc repro
```

DVC exécute les étapes dans l'ordre et met les sorties en cache. Le premier lancement télécharge le dataset depuis UCI.

## 5. Consulter MLflow

Dans un deuxième terminal, toujours à la racine du projet :

```powershell
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

Ouvrir ensuite http://127.0.0.1:5000.

## 6. Prédire un exemple

```powershell
python src/infer/predict.py
```

## 7. Vérifications utiles

```powershell
dvc status
dvc dag
dvc metrics show
```

## 8. Git et partage DVC

Après le premier `dvc repro` :

```powershell
git status
git add -A
git commit -m "Add DVC MLflow Adult Income pipeline"
```

Pour sauvegarder les données DVC hors du dépôt Git, configurez un remote DVC (exemple à adapter) :

```powershell
dvc remote add -d storage <URL_DU_STOCKAGE>
dvc push
```

Le dataset et les sorties suivies par DVC ne sont pas à committer directement dans Git. Git versionne `dvc.yaml`, `params.yaml` et les fichiers `.dvc`/métadonnées DVC.
