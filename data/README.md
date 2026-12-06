# Données

Les fichiers de la compétition **DATATOUR 2026** (Data Afrique Hub) ne sont **pas versionnés** dans ce dépôt : ils sont
volumineux (≈ 220 Mo) et appartiennent à l’organisateur de la compétition. `.gitignore` exclut `data/*.csv`.

## Fichiers attendus

| Fichier | Lignes | Périodes | Étiquettes | Utilisation |
|---|---|---|---|---|
| `train.csv` | 1 290 081 | 0 – 105 | oui (`fraud_flag`) | apprentissage (0–74) et validation finale (75–105) dans `notebook.ipynb` |
| `test.csv` | 430 100 | 106 – 143 | non | réservé à la phase 2 (simulation de déploiement), pas utilisé pour l'instant |

Colonnes : `id`, `period`, `operation`, `amount`, `origin_account`, `origin_balance_before`, `origin_balance_after`,
`destination_account`, `destination_balance_before`, `destination_balance_after`, et `fraud_flag` (dans `train.csv` seulement).
Le dictionnaire détaillé se trouve dans le [README principal](../README.md#2-les-données).

## Où les récupérer

1. Se connecter (ou créer un compte) sur la plateforme Data Afrique Hub : https://competition.dataafriquehub.org/login
2. Ouvrir la compétition **DATATOUR 2026**, onglet des données.
3. Télécharger `train.csv` et `test.csv` et les placer **dans ce dossier** (`data/`).

Le notebook cherche `data/train.csv` à partir du dossier courant. On peut aussi indiquer un autre emplacement avec la
variable d'environnement `FRAUD_DATA_DIR`.
