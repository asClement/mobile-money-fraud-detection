# Détection de fraude Mobile Money — jusqu'où un modèle peut‑il aller ?

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/env-uv-DE5FE9)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-2b6cb0)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)
![SHAP](https://img.shields.io/badge/explicabilité-SHAP-d1495b)
![Statut](https://img.shields.io/badge/phase%201-terminée-2a9d8f)

Projet personnel de data science construit à partir des données de la compétition **DATATOUR 2026** (Data Afrique Hub) :
détecter les transactions frauduleuses dans un service de mobile money. Je ne cherche pas ici à gagner un leaderboard. Le projet
traite le problème comme on le ferait en entreprise : validation **temporelle**, hypothèses explicites et testées, variables
calculées **sans regarder le futur**, benchmark de 9 modèles (y compris de l'apprentissage profond), évaluation en alertes
réellement exploitables, interprétabilité et tests de robustesse.

Le résultat principal n'est pas un score mais un **diagnostic** : ces données contiennent une poche de fraude presque parfaitement
détectable, et un reste quasiment imprévisible. Le modèle final détecte la première avec **99,7 % de précision** et atteint le
plafond de ce que les données permettent sur le reste. Ce README raconte tout le travail ; le notebook contient le code et les détails.

> **Tout le travail est dans [`notebook.ipynb`](notebook.ipynb)** (exécuté, 80 cellules, ≈ 20 min). Les 23 figures sont dans [`figures/`](figures/).

<details>
<summary><b>English summary</b></summary>

End‑to‑end fraud‑detection study on the DATATOUR 2026 mobile‑money dataset (1.29 M labelled transactions). With a strict
temporal protocol (train on periods 0–74, one‑shot evaluation on 75–105), causal account‑behaviour features and a benchmark of
9 models (logistic regression, random forest, four gradient‑boosting libraries, an MLP and two GRU sequence models), all
models land within 0.005 PR‑AUC of each other. The analysis explains why: 100 % of fraud sits in one operation type, and the
predictable part is a population of fraudulent sender accounts recognisable by their usage pattern (98 % fraud). Outside it,
labels are statistically indistinguishable from noise. The final LightGBM reaches PR‑AUC 0.367 (base rate 0.139; 95 % CI
0.359–0.375), 99.7 % precision on the top 0.5 % of alerts, and matches an optimistic upper bound trained with future data.
SHAP, a surrogate tree and eight robustness tests (bootstrap, temporal stability, seeds, training window, ablation, noise,
adversarial camouflage, cold start) complete the study.

</details>

---

## Résultats en un coup d'œil


| Indicateur (validation finale, 31 périodes jamais vues)                       | Valeur                                                       |
| ------------------------------------------------------------------------------ | ------------------------------------------------------------ |
| PR‑AUC (métrique de la compétition)                                         | **0,367** — IC 95 % : 0,359 – 0,375 (taux de base : 0,139) |
| ROC‑AUC globale / à l'intérieur de`op_03`                                   | 0,828 / 0,526                                                |
| Précision des 0,5 % de transactions les mieux classées (1 351 alertes)       | **99,7 %**                                                   |
| Rappel des fraudes (en nombre / en montant) avec 5 % d'alertes                 | 13,6 % / 15,7 %                                              |
| Seuil « précision 90 % » fixé en validation croisée → précision obtenue | 0,325 →**89,5 %**                                           |
| Écart de PR‑AUC entre les 9 modèles du benchmark (validation croisée)      | 0,005                                                        |
| Modèle entraîné*avec accès au futur* (borne optimiste)                     | 0,365, soit pas mieux que le modèle final                   |

![Évaluation finale](figures/16_final_evaluation.png)

*En haut à gauche, la courbe précision–rappel : un haut de classement presque parfait, puis un plateau proche du taux de fraude
des `op_03`. En bas à droite, la distribution des scores : un petit groupe de fraudes isolé vers 0,9–1, et tout le reste mélangé autour de 0,3.*

---

## Sommaire

1. [Contexte et objectif](#1-contexte-et-objectif)
2. [Les données](#2-les-données)
3. [Protocole de validation](#3-protocole-de-validation)
4. [Hypothèses de travail](#4-hypothèses-de-travail)
5. [Qualité des données](#5-qualité-des-données)
6. [Analyse exploratoire : 14 hypothèses testées](#6-analyse-exploratoire--14-hypothèses-testées)
7. [Définition du problème et métriques](#7-définition-du-problème-et-métriques)
8. [Feature engineering](#8-feature-engineering)
9. [Modélisation et benchmark](#9-modélisation-et-benchmark)
10. [Évaluation finale](#10-évaluation-finale)
11. [Analyse du plafond](#11-analyse-du-plafond)
12. [Interprétabilité](#12-interprétabilité)
13. [Robustesse](#13-robustesse)
14. [Conclusions, limites et suite](#14-conclusions-limites-et-suite)
15. [Reproduire le projet](#15-reproduire-le-projet)
16. [Références](#16-références)

---

## 1. Contexte et objectif

**Pourquoi ce problème compte.** Le mobile money est une infrastructure financière de masse, surtout en Afrique subsaharienne :
plus de 2 000 milliards de dollars y ont transité en 2025 pour 2,3 milliards de comptes enregistrés **[R1]**. Les utilisateurs sont
souvent peu bancarisés, et chaque fraude non détectée est une perte directe pour eux. Comme les vraies données de transactions
sont privées, la recherche s'appuie sur des données simulées par agents, dont le simulateur PaySim, calibré sur un opérateur
africain **[R2]**. Les données de DATATOUR 2026 ont la même structure.

**La compétition.** Il fallait prédire `fraud_flag` pour chaque transaction du jeu de test, avec la **PR‑AUC** comme métrique
officielle. Mon meilleur score public était **0,338**, pour environ **0,355** chez les meilleures équipes.

**Ce que ce projet fait de plus.**

- Une validation **temporelle** qui reproduit un déploiement réel, au lieu d'un découpage aléatoire optimiste.
- Des variables comportementales calculées **uniquement avec le passé**, avec un test automatique qui le prouve.
- Un benchmark large, de la régression logistique aux réseaux récurrents.
- Une évaluation qui traduit le score en **alertes utiles** pour une équipe anti‑fraude.
- Une **analyse du plafond** : jusqu'où un modèle peut‑il aller sur ces données, et pourquoi ?
- Une étude d'interprétabilité et huit tests de robustesse.

---

## 2. Les données

`train.csv` contient **1 290 081 transactions étiquetées** (périodes 0 à 105) ; `test.csv` contient 430 100 transactions sans
étiquette (périodes 106 à 143). Les fichiers ne sont pas versionnés dans ce dépôt (voir [`data/README.md`](data/README.md)).


| Colonne                                 | Description                                                                |
| --------------------------------------- | -------------------------------------------------------------------------- |
| `id`                                    | identifiant de la transaction ; les numéros sont croissants dans le temps |
| `period`                                | unité de temps ordonnée (jour, semaine… non précisé)                  |
| `operation`                             | type d'opération anonymisé :`op_01` à `op_05`                           |
| `amount`                                | montant                                                                    |
| `origin_account`, `destination_account` | comptes émetteur (`acc_o_…`) et destinataire (`acc_d_…`), anonymisés   |
| `origin_balance_before/after`           | solde de l'émetteur avant et après la transaction                        |
| `destination_balance_before/after`      | solde du destinataire avant et après                                      |
| `fraud_flag`                            | cible : 1 si la transaction est frauduleuse                                |

**Nature probable des opérations**, déduite des mouvements de soldes (une hypothèse, puisque les codes sont anonymisés) :


| Code             | Comportement observé                                                      | Interprétation probable             | Fraudes               |
| ---------------- | -------------------------------------------------------------------------- | ------------------------------------ | --------------------- |
| `op_01`, `op_02` | l'émetteur est débité, le destinataire n'est jamais crédité           | paiement marchand ou retrait         | 0                     |
| `op_03`          | débit de l'émetteur, crédit du destinataire ; montant médian ≈ 23 000 | **transfert** entre comptes          | **100 % des fraudes** |
| `op_04`          | le solde de l'émetteur**augmente**                                        | dépôt (comme`CASH_IN` dans PaySim) | 0                     |
| `op_05`          | débit et crédit ; montant médian ≈ 700                                 | petit transfert                      | 0                     |

---

## 3. Protocole de validation


| Bloc              | Périodes  | Transactions | Taux de fraude | Rôle                                                                         |
| ----------------- | ---------- | ------------ | -------------- | ----------------------------------------------------------------------------- |
| Apprentissage     | 0 – 74    | 1 019 826    | 9,01 %         | EDA, feature engineering, validation croisée, choix et réglage des modèles |
| Validation finale | 75 – 105  | 270 255      | 13,94 %        | **une seule** évaluation, à la toute fin                                    |
| `test.csv`        | 106 – 143 | 430 100      | inconnu        | réservé à une future simulation de déploiement                            |

**Pourquoi un découpage temporel.** Un découpage aléatoire mettrait des transactions d'un même compte des deux côtés : le modèle
« reconnaîtrait » des comptes déjà vus et son score serait gonflé. Ici, on apprend sur le passé et on note l'avenir, comme en production.

**Validation croisée temporelle** à l'intérieur des périodes 0–74 : quatre blocs à fenêtre croissante. On apprend sur tout ce qui
précède les périodes 35, 45, 55 et 65, puis on évalue sur les 10 périodes suivantes. Tous les choix (modèle, hyperparamètres,
seuils) sont faits sur ces blocs. La validation finale ne sert jamais à décider quoi que ce soit.

**L'EDA n'utilise que les périodes 0–74**, pour que les hypothèses ne soient pas construites sur les données qui servent à noter le modèle.

---

## 4. Hypothèses de travail

Les données ne disent rien du contexte d'utilisation du modèle. Huit hypothèses explicites l'encadrent ; les plus fragiles sont
testées en section 13.


| ID | Hypothèse                                                                                                 | Vérification / conséquence                                                        |
| -- | ---------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| A1 | `period` est une unité de temps ordonnée                                                                 | cohérent avec l'ordre des`id`                                                      |
| A2 | dans une période, l'ordre des`id` est chronologique                                                       | vérifié :`id` strictement croissants, période jamais décroissante               |
| A3 | une variable n'est valide que si elle est calculable**au moment** de la transaction                        | test automatique de causalité (section 8)                                          |
| A4 | les étiquettes de fraude arrivent**avec retard** (enquêtes) **[R8]**                                     | le modèle principal n'utilise aucune étiquette passée ; une variante est testée |
| A5 | la revue humaine est limitée : on évalue les k % de transactions les mieux classées (0,5 / 1 / 2 / 5 %) | métriques « à budget d'alerte »                                                 |
| A6 | les opérations autres que`op_03` ne contiennent pas de fraude                                             | 0 fraude sur plus de 700 000 transactions ; à surveiller en production             |
| A7 | la période 75–105 représente le déploiement                                                            | utilisée une seule fois                                                            |
| A8 | une fraude manquée coûte plus cher qu'une fausse alerte                                                  | on suit le rappel (aussi en montant) et le F2                                       |

---

## 5. Qualité des données

- **Aucune valeur manquante, aucun doublon.** Les `id` confirment l'ordre temporel (A1, A2).
- **Deux populations de comptes disjointes** : 13 431 comptes émetteurs et 15 818 comptes destinataires, sans aucun recouvrement.
  On ne peut donc pas suivre l'argent de compte en compte ; l'analyse de graphe se limite à un graphe biparti émetteur → destinataire.
- **Identités comptables** : environ 90 % des transferts vérifient exactement « solde après = solde avant ∓ montant », avec une
  tolérance d'un centime (près de 40 % des lignes présentent un écart de 0,01 sur au moins un des deux soldes, dû aux arrondis). Les exceptions (soldes inchangés,
  soldes négatifs) existent **dans toutes les opérations**, y compris celles sans aucune fraude : une incohérence comptable n'est
  donc pas, en soi, une signature de fraude.
- **Seuls 7 comptes émetteurs de la validation sont inconnus en apprentissage** : l'historique des comptes est disponible au moment du scoring.

---

## 6. Analyse exploratoire : 14 hypothèses testées

Chaque question pose une hypothèse **avant** de regarder les données, puis la teste (intervalles de confiance de Wilson,
tests statistiques, simulations). Verdicts : ✅ confirmée, ❌ rejetée, ⚠️ nuancée.


| #   | Hypothèse                                                              | Verdict | Ce que montrent les données                                                                                                                                                                                                         |
| --- | ----------------------------------------------------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| H1  | La fraude est rare et stable dans le temps                              | ⚠️    | 9 % des transactions. Le taux global varie de 4 % à 18 % selon les périodes, mais**uniquement** parce que le volume des autres opérations varie ; à l'intérieur de `op_03`, il est stable (≈ 31 %) à partir de la période 49 |
| H2  | La fraude se concentre sur quelques types d'opérations                 | ✅      | **100 % des fraudes sont des `op_03`**, dont 31,3 % sont frauduleuses                                                                                                                                                                |
| H3  | Les fraudes ont des montants atypiques                                  | ⚠️    | Fenêtre dure : aucune fraude sous 19 815 ni au‑dessus de 559 774. Mais à l'intérieur, les distributions se superposent (KS = 0,048) : le montant sert à**exclure**, pas à détecter                                            |
| H4  | Les incohérences de solde signalent la fraude                          | ⚠️    | 87 % des`op_03` sont cohérentes (taux ≈ 30 %) ; les cas incohérents montent jusqu'à ≈ 60 %, mais ne représentent que 13 % des `op_03`                                                                                          |
| H5  | Le flux a une structure temporelle (rafales, position dans la période) | ❌      | Aucune position plus risquée ; autocorrélation des étiquettes ≤ 0,014                                                                                                                                                            |
| H6  | Certains comptes émetteurs sont frauduleux                             | ✅      | Indice de dispersion 3,8 (1 si la fraude tombait au hasard).**696 comptes ont 100 % de fraude**, contre 1 attendu par hasard                                                                                                         |
| H7  | Ces comptes ont un profil d'usage reconnaissable                        | ✅      | Les comptes qui ne font**que des `op_03` et des `op_05`** ont **98,2 % de fraude**, avec un solde médian de 29 610 contre 3,4 millions pour les autres. C'est **le signal principal** du jeu de données                            |
| H8  | Une petite`op_05` précède la fraude (hypothèse de la compétition)   | ❌      | Hors du profil H7, l'opération précédente ne change presque rien (+1,5 point). L'intuition captait en fait le profil de compte                                                                                                    |
| H9  | Il existe des comptes destinataires « mules »                         | ❌      | Dispersion 1,40, proche du hasard ; pas de compte collecteur                                                                                                                                                                         |
| H10 | Le graphe émetteur → destinataire est informatif                      | ⚠️    | Un destinataire nouveau : 33,0 % de fraude contre 28,7 %. Effets faibles et redondants avec l'ancienneté du compte                                                                                                                  |
| H11 | La vélocité (rafales, délais) trahit la fraude                       | ❌      | Aucun effet ; seule l'**ancienneté** compte (51 % de fraude à la première transaction d'un compte)                                                                                                                                |
| H12 | Un montant inhabituel pour le compte est suspect                        | ❌      | Effet**inverse** : les montants très supérieurs à l'habitude du compte sont *moins* souvent frauduleux (18 % contre 30 %)                                                                                                         |
| H13 | Les comptes « normaux » portent un signal exploitable                 | ❌      | Meilleure AUC univariée : 0,541. Un modèle obtient 0,71 sur ses données d'apprentissage mais**0,506** sur les périodes suivantes, contre au plus 0,503 pour des modèles entraînés sur des étiquettes mélangées             |
| H14 | Pas de dérive entre apprentissage et validation                        | ⚠️    | Les montants et soldes sont stables ; les compteurs d'historique dérivent mécaniquement, car les comptes vieillissent                                                                                                              |

### Les trois résultats qui structurent tout le projet

**1. Le problème réel est plus petit qu'il n'y paraît (H2).** Une règle « pas `op_03` ⇒ légitime » écarte 70 % des transactions
sans erreur. Si on place ces transactions en bas du classement, la PR‑AUC globale devient **exactement égale** à la PR‑AUC
calculée parmi les `op_03` (vérifié numériquement). Un modèle à 0,31 de PR‑AUC ne fait donc pas mieux que le hasard dans `op_03`.

![Opérations](figures/02_q2_operations.png)

**2. Le signal est un profil de compte, pas une transaction (H6–H7).** La distribution des taux de fraude par compte émetteur suit
la loi binomiale attendue sous l'hypothèse « fraude au hasard »… sauf un pic de 696 comptes à 100 %. Ces comptes ne font que des
`op_05` et des `op_03`, avec des soldes environ 100 fois plus faibles. Ils représentent 23 % des `op_03` au début de l'historique
(périodes 0–7) mais seulement 1,6 % ensuite, ce qui explique le taux de fraude très élevé des premières périodes.

![Dispersion par compte](figures/06_q6_origin_dispersion.png)
![Profil de compte](figures/07_q7_profile.png)

**3. Ailleurs, les étiquettes sont quasi imprévisibles (H13).** Pour les comptes hors profil, un modèle apprend du bruit : AUC de
0,71 sur ses propres données, 0,506 [IC 95 % : 0,501–0,512] sur les périodes suivantes. C'est à peine mieux que des modèles
entraînés sur des étiquettes mélangées au hasard. Ce test, mené **avant** toute modélisation, fixe un plafond à n'importe quel algorithme.

![Test de bruit](figures/13_q13_noise_test.png)

---

## 7. Définition du problème et métriques

**Architecture en deux étages.**

- **Étage 1 :** une règle structurelle, « `operation ≠ op_03` ⇒ score 0 » (hypothèse A6).
- **Étage 2 :** un modèle appris **uniquement sur les `op_03`**, où environ 31 % des transactions sont frauduleuses.

**Pourquoi plusieurs métriques :**


| Métrique                                                                               | Pourquoi                                                                                                                          |
| --------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| **PR‑AUC** (métrique principale)                                                      | métrique de la compétition ; centrée sur la classe positive, plus informative que la ROC‑AUC en cas de déséquilibre**[R3]** |
| ROC‑AUC globale**et** ROC‑AUC dans `op_03`                                            | la globale récompense surtout l'étage 1, qui est trivial ; celle de`op_03` mesure la vraie séparation                          |
| Précision, rappel et**rappel en montant** à budget d'alerte fixé (0,5 / 1 / 2 / 5 %) | ce qu'obtient réellement une équipe d'analystes à capacité limitée**[R8]**                                                   |
| Rappel à précision ≥ 90 %                                                            | ce qu'on peut bloquer automatiquement avec très peu de faux positifs                                                             |
| F1 / F2 au seuil choisi en validation croisée                                          | décision binaire ; le F2 privilégie le rappel (A8)                                                                              |
| Brier, log‑loss, courbe de calibration                                                 | le score peut‑il servir de probabilité ?                                                                                        |

---

## 8. Feature engineering

### 8.1 Cinq familles de variables (58 au total, 57 utilisées par les modèles)


| Famille                    | Exemples                                                                                                                                                                                                             | Lien avec l'EDA                                 |
| -------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| Transaction                | montant (brut, log, centimes), soldes, montant / solde                                                                                                                                                               | H3 : fenêtre de montant ; niveau de solde (H7) |
| Cohérence comptable       | écarts de solde émetteur et destinataire, soldes inchangés, solde destinataire nul,**saut de solde** (le solde « avant » diffère de celui laissé par la transaction précédente du compte)                   | H4                                              |
| Historique de l'émetteur  | nombre d'opérations passées par type, « a déjà fait une`op_01`/`op_02`/`op_04` », part de `op_03`, ancienneté, délai depuis la dernière opération, opération précédente, montant comparé aux habitudes | H6, H7, H8, H11, H12                            |
| Historique du destinataire | mêmes compteurs côté destinataire                                                                                                                                                                                 | H9                                              |
| Graphe biparti             | paire déjà vue, nombre de destinataires distincts (*fan‑out*), d'émetteurs distincts (*fan‑in*)                                                                                                                 | H10                                             |

**Volontairement exclus :** `id`, `period` (un modèle ne doit pas apprendre une date), les identifiants de compte bruts (le modèle
mémoriserait des comptes au lieu d'apprendre des comportements) et, pour le modèle principal, toute variable construite à partir des étiquettes.

### 8.2 Test automatique : aucune variable ne regarde le futur

Si une variable n'utilise que le passé, sa valeur ne change pas quand on supprime toutes les transactions postérieures. Les 58
variables sont donc recalculées sur les seules périodes 0–60, puis comparées à celles calculées sur tout le jeu de données. Résultat :
**0 différence sur 908 719 transactions**. Le notebook s'arrête si ce test échoue.

### 8.3 Contrôle de fuite

Une variable qui prédit presque parfaitement la cible à elle seule signale en général une fuite. C'était le cas de `amount_class`
pendant la compétition : elle était construite à partir des montants des fraudes. Ici, la meilleure variable seule atteint une
PR‑AUC de 0,428 pour un taux de base de 0,313 : aucun signe de fuite. Les variables en tête sont celles du profil de compte.

### 8.4 Variante avec historique d'étiquettes « gelé »

Pour tester A4, on ajoute le taux de fraude passé de chaque compte, lissé vers la moyenne. Règle stricte : une transaction de la
période *p* ne voit que les étiquettes des périodes < *p*, et plus aucune étiquette n'arrive après la date de mise en production
simulée. Résultat en section 9.

---

## 9. Modélisation et benchmark

### 9.1 Les modèles comparés


| Famille                   | Modèle                                                                                          | Question posée                                                 |
| ------------------------- | ------------------------------------------------------------------------------------------------ | --------------------------------------------------------------- |
| Règles                   | hasard dans`op_03` ; règle « profil » ; règle « profil + fenêtre de montant »             | quelle est l'échelle des scores ?                              |
| Linéaire                 | régression logistique (variables transformées en quantiles gaussiens)                          | qu'apporte le non‑linéaire ?                                  |
| Bagging                   | Random Forest                                                                                    | robuste au bruit                                                |
| Boosting                  | HistGradientBoosting, LightGBM**[R5]**, XGBoost **[R6]**, CatBoost **[R7]**                      | état de l'art sur données tabulaires**[R10]**                 |
| Deep learning tabulaire   | MLP (2 couches cachées, dropout)                                                                | un réseau fait‑il mieux que les arbres ?                      |
| Deep learning séquentiel | GRU**[R9]** sur les 16 dernières transactions du compte émetteur + variables de la transaction | existe‑t‑il un signal de séquence que les compteurs ratent ? |
| Deep learning « brut »  | le même GRU,**sans** feature engineering (seul le délai entre transactions est dérivé)          | un réseau redécouvre‑t‑il seul le profil de compte ?        |

Les réseaux utilisent un *early stopping* sur les 5 dernières périodes de leur fenêtre d'apprentissage.

### 9.2 Résultats en validation croisée temporelle (PR‑AUC dans `op_03`, 4 blocs)


| Modèle                                                     | PR‑AUC moyenne | Écart‑type | Temps (4 blocs) |
| ----------------------------------------------------------- | --------------- | ---------- | --------------- |
| Ensemble (moyenne des rangs : LightGBM optimisé + CatBoost + XGBoost) | 0,3913 | 0,020 | —       |
| **LightGBM optimisé**                                      | **0,3912**      | 0,019      | 8 s             |
| CatBoost                                                    | 0,3911          | 0,020      | 43 s            |
| LightGBM (réglages par défaut)                            | 0,3909          | 0,020      | 13 s            |
| XGBoost                                                     | 0,3901          | 0,019      | 24 s            |
| HistGradientBoosting                                        | 0,3896          | 0,019      | 10 s            |
| Random Forest                                               | 0,3888          | 0,020      | 89 s            |
| MLP                                                         | 0,3882          | 0,018      | 30 s            |
| GRU séquence + variables                                   | 0,3874          | 0,017      | 128 s           |
| GRU brut (sans feature engineering)                         | 0,3874          | 0,019      | 137 s           |
| Régression logistique                                      | 0,3862          | 0,018      | 108 s           |
| Règle « profil + fenêtre de montant »                   | 0,3805          | 0,006      | —              |
| Règle « profil »                                         | 0,3742          | 0,006      | —              |
| Hasard dans`op_03`                                          | 0,3001          | 0,020      | —              |

*Temps mesurés sur une machine à 2 cœurs ; ils varient d'une exécution à l'autre.*

![Benchmark](figures/15_benchmark_cv.png)

**Lecture.**

- Les 9 modèles du benchmark tiennent dans **0,005 point** de PR‑AUC, moins que l'écart entre deux blocs temporels pour un même modèle.
- Une règle à deux conditions fait déjà 0,381 ; les modèles n'ajoutent qu'environ 0,01.
- Le deep learning n'apporte rien. En revanche, le GRU **sans aucune variable construite** atteint 0,387 : il retrouve seul, dans
  les séquences brutes, l'essentiel du profil de compte. Le signal est simple, et c'est la quantité d'information, pas la capacité
  du modèle, qui limite la performance.
- Les scores baissent d'un bloc à l'autre (de ≈ 0,42 à ≈ 0,375) parce que les comptes frauduleux faciles à détecter se raréfient.

### 9.3 Réglage et expériences ciblées


| Expérience                                          | PR‑AUC (CV) | Effet                                           | Décision                                                                                                            |
| ---------------------------------------------------- | ------------ | ----------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| LightGBM par défaut                                 | 0,3909       | —                                              | —                                                                                                                   |
| Réglage (recherche aléatoire de 12 configurations) | 0,3912       | +0,0003                                         | retenu : arbres plus petits (15 feuilles, 200 arbres, ≥ 300 observations par feuille), plus régularisés           |
| + pondération des classes                           | 0,3907       | −0,0005 ; Brier dégradé (0,226 contre 0,196) | rejeté : déséquilibre modéré, et la calibration en pâtit                                                       |
| + historique d'étiquettes gelé (A4)                | 0,3906       | −0,0006                                        | rejeté : le comportement observé contient déjà l'information ; le modèle ne dépend pas du délai des enquêtes |

### 9.4 Choix du modèle final

Règle fixée **avant** de voir les résultats : on retient le meilleur score en validation croisée, **sauf** s'il dépasse
LightGBM optimisé de moins d'un écart‑type de ce dernier. Dans ce cas, on préfère le modèle le plus simple. Le meilleur score est
celui de l'ensemble (moyenne des rangs de LightGBM optimisé, CatBoost et XGBoost), qui ne devance LightGBM optimisé que de 0,0001
pour un écart‑type de 0,019 : **le modèle final est LightGBM optimisé**, un seul modèle, plus rapide et directement explicable avec SHAP.

---

## 10. Évaluation finale

Chaque modèle est réappris sur toutes les `op_03` des périodes 0–74, puis évalué **une seule fois** sur les périodes 75–105.

### 10.1 Tous les modèles sur la validation finale


| Modèle | PR‑AUC (CV) | PR‑AUC (validation) | ROC‑AUC `op_03` | Précision @1 % | Rappel @5 % |
| --- | --- | --- | --- | --- | --- |
| **LightGBM optimisé** | 0,3912 | **0,3666** | 0,526 | 67,3 % | 13,6 % |
| XGBoost | 0,3901 | 0,3652 | 0,525 | 66,2 % | 13,6 % |
| HistGradientBoosting | 0,3896 | 0,3652 | 0,525 | 66,8 % | 13,5 % |
| LightGBM | 0,3909 | 0,3645 | 0,525 | 66,4 % | 13,4 % |
| Random Forest | 0,3888 | 0,3640 | 0,525 | 66,3 % | 13,4 % |
| Régression logistique | 0,3862 | 0,3638 | 0,523 | 67,6 % | 13,3 % |
| Règle « profil + fenêtre de montant » | 0,3805 | 0,3634 | 0,523 | 66,9 % | 13,5 % |
| MLP | 0,3882 | 0,3633 | 0,522 | 66,4 % | 13,4 % |
| GRU séquence + variables | 0,3874 | 0,3628 | 0,520 | 67,2 % | 13,4 % |
| CatBoost | 0,3911 | 0,3627 | 0,523 | 66,1 % | 13,2 % |
| Règle « profil » | 0,3742 | 0,3626 | 0,521 | 66,8 % | 13,5 % |
| GRU brut | 0,3874 | 0,3606 | 0,524 | 62,5 % | 13,5 % |
| Hasard dans `op_03` | 0,3001 | 0,3095 | 0,502 | 30,8 % | 11,1 % |

Les modèles restent groupés (écart de 0,006), et la règle à deux conditions est à 0,003 du meilleur modèle : l'avance de 0,011
qu'avaient les modèles en validation croisée a presque disparu. Le classement entre modèles ne se transpose pas d'une évaluation à
l'autre (corrélation de rang de 0,54 entre les 10 modèles) : leurs différences sont dans le bruit. Le score baisse entre
la validation croisée et la validation finale pour la même raison qu'entre les blocs : la poche de fraude facile est encore plus
rare après la période 75 (1,2 % des `op_03`).

### 10.2 Le modèle final en détail


| Budget d'alerte        | Alertes | Précision | Rappel (nombre) | Rappel (montant) |
| ---------------------- | ------- | ---------- | --------------- | ---------------- |
| 0,5 % des transactions | 1 351   | **99,7 %** | 3,6 %           | 3,5 %            |
| 1 %                    | 2 703   | 67,3 %     | 4,8 %           | 6,7 %            |
| 2 %                    | 5 405   | 49,1 %     | 7,1 %           | 9,6 %            |
| 5 %                    | 13 513  | 37,9 %     | 13,6 %          | 15,7 %           |

- **Deux régimes.** Un haut de classement très pur : 3,9 % des fraudes sont trouvées avec une précision ≥ 90 %. Ensuite, un plateau
  proche du taux de base. La ROC‑AUC globale (0,828) est flatteuse ; la ROC‑AUC dans `op_03` (0,526) dit la vérité.
- **Les seuils se transposent dans le temps.** Le seuil « précision 90 % », choisi sur la validation croisée (0,325), donne
  **89,5 %** de précision sur la validation finale, pour 0,62 % des transactions alertées. Le seuil qui maximise le F1 revient à
  alerter presque toutes les `op_03` (45 % des transactions) : c'est un signe de plus qu'en dehors du haut de classement, le
  modèle ne sépare pas les classes.
- **Calibration correcte.** Brier de 0,207, contre 0,213 pour une prédiction constante ; les probabilités prédites suivent les
  fréquences observées.

---

## 11. Analyse du plafond

Un score n'a de sens que comparé à ce qui est atteignable. *Ce diagnostic a posteriori utilise les étiquettes de la validation,
mais aucune décision de modélisation n'en dépend.*


| Repère                                                                                                              | PR‑AUC (validation,`op_03`) |
| -------------------------------------------------------------------------------------------------------------------- | ---------------------------- |
| Hasard                                                                                                               | 0,309                        |
| Oracle qui connaît**à l'avance** tous les comptes du profil frauduleux                                             | 0,363                        |
| **Modèle final** (aucune information sur le futur)                                                                  | **0,367**                    |
| LightGBM entraîné**avec le futur** (périodes 0–74 + 80 % des comptes de 75–105, évalué sur les 20 % restants) | 0,365                        |

Même avec accès au futur, un modèle ne fait pas mieux que le modèle final : **il est au plafond de ce que ces données permettent.**
Il égale l'oracle sans connaître l'avenir, parce qu'il reconnaît les comptes frauduleux à leur comportement et exploite en plus la
fenêtre de montant et les débuts de compte. Parmi ses 1 % d'alertes, 53 % viennent de comptes qui n'ont jamais fait
d'`op_01`/`op_02`/`op_04`. Hors de cette poche (1,2 % des `op_03` de la validation), le taux de fraude est de ≈ 30 % et reste
quasi imprévisible (H13). Les meilleurs scores de la compétition (≈ 0,355) sont du même ordre : **le plafond vient des données,
pas du choix d'algorithme.**

---

## 12. Interprétabilité

![SHAP](figures/17_shap_beeswarm.png)

- **SHAP** **[R4]** et l'**importance par permutation** s'accordent : `o_has_op_01_02_04` (le compte a‑t‑il déjà fait une
  `op_01`/`op_02`/`op_04` ?), `o_amt_ratio_op03` (montant comparé aux `op_03` passées du compte) et `amount` dominent.
- La famille « historique émetteur » porte **63 %** de l'importance SHAP (transaction : 26 %, destinataire : 9 %, graphe : 1 %,
  cohérence comptable : 1 %). Le modèle a bien appris le profil de compte de l'EDA, pas une corrélation fortuite.
- Les effets sont **cohérents avec l'EDA** : un montant élevé, ou nettement supérieur à l'habitude du compte, fait *baisser* le risque (H3, H12).
- **Cas individuels.** Le vrai positif le mieux noté (0,98) est un compte sans aucune `op_01`/`op_02`/`op_04`, avec un solde très
  faible. Le faux positif le mieux noté obtient 0,38 : il dépasse le seuil d'alerte « précision 90 % » (0,325) et serait
  donc alerté, mais il reste loin des ≈ 0,95 de la poche sûre, où n'entre aucune transaction légitime de l'échantillon. Le faux négatif type est la fraude d'un compte ancien et normal, d'un montant élevé : rien ne la distingue (H13).

**Arbre de substitution.** Un arbre de profondeur 3, entraîné à imiter le modèle, reproduit **99 %** de la variance de son score.
Toute la logique tient en quelques règles lisibles par un analyste :

```
le compte n'a jamais fait d'op_01/02/04 ?
├── oui → score ≈ 0,95 – 0,98
└── non → montant > 2× la moyenne des op_03 passées du compte ?
          ├── oui → score ≈ 0,01
          └── non → score ≈ 0,26 – 0,30
```

---

## 13. Robustesse

Huit tests sur la validation finale, avec le modèle LightGBM optimisé.


| #  | Question                                            | Méthode                                                                                                             | Résultat                                                                                                                          |
| -- | --------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| R1 | Le score est‑il précis ?                          | bootstrap en ré‑échantillonnant les**comptes**, car les transactions d'un même compte ne sont pas indépendantes | PR‑AUC 0,367 [0,359 – 0,375] ; précision @1 % : 67 % [63 – 72 %]. Demi‑largeur ≈ 0,008 : les écarts entre modèles (≤ 0,006) sont de l'ordre du bruit |
| R2 | Est‑il stable dans le temps ?                      | PR‑AUC période par période sur 75–105                                                                            | pente −0,003 par 10 périodes (p = 0,22) : pas de dégradation                                                                    |
| R3 | Dépend‑il du hasard de l'apprentissage ?          | 5 graines aléatoires                                                                                                | écart‑type 0,0003                                                                                                                |
| R4 | Combien d'historique faut‑il pour apprendre ?      | apprentissage sur les 15 / 30 / 50 / 75 dernières périodes                                                         | 0,356 / 0,366 / 0,367 / 0,367 : 50 périodes suffisent ; c'est le volume d'exemples du profil qui compte, pas les toutes premières périodes |
| R5 | Quelles variables sont indispensables ?             | ablation, famille par famille                                                                                        | sans historique émetteur : −0,014 ; les autres familles : perte ≤ 0,002. L'historique émetteur**seul** fait 0,365                    |
| R6 | Résiste‑t‑il au bruit ?                          | bruit multiplicatif de 0,1 / 1 / 5 % sur montants et soldes                                                          | 0,366 / 0,367 / 0,365 : quasi insensible                                                                                                 |
| R7 | Un fraudeur peut‑il le contourner ?                | camouflage en 3 niveaux (voir ci‑dessous)                                                                           | la poche sûre diminue d'environ un tiers sans disparaître                                                                        |
| R8 | Que se passe‑t‑il au lancement, sans historique ? | variables recalculées en « oubliant » l'historique avant la période 45, 65 ou 75                                 | 0,358 / 0,343 /**0,336** : le modèle a besoin d'historique                                                                        |

**R7 en détail.** Les comptes frauduleux essaient de ressembler à des comptes normaux, avec des efforts croissants :


| Camouflage                                   | PR‑AUC | Rappel à précision ≥ 90 % | Score moyen des comptes ciblés |
| -------------------------------------------- | ------- | ---------------------------- | ------------------------------- |
| aucun                                        | 0,3666  | 3,95 %                       | 0,97                            |
| une fausse`op_02`                            | 0,3666  | 3,95 %                       | 0,57                            |
| + mélange d'opérations « normal »        | 0,3650  | 3,68 %                       | 0,45                            |
| + solde gonflé au niveau d'un compte normal | 0,3605  | 2,52 %                       | 0,42                            |

Une seule fausse opération fait chuter les probabilités, mais ces comptes restent en tête du classement, car le modèle s'appuie
sur des signaux redondants (aucune `op_04`, part de `op_03`, solde faible). Il faut aussi gonfler le solde, ce qui coûte de
l'argent au fraudeur, pour vraiment réduire la détection. Limite de ce test : il modifie des variables sans simuler toutes les
conséquences d'une vraie opération.

![Robustesse](figures/23_robustness_stress.png)

---

## 14. Conclusions, limites et suite

### Ce que le projet montre

1. **Le problème réel est plus petit qu'il n'y paraît.** 100 % des fraudes sont des `op_03` ; une règle structurelle traite 70 %
   des transactions, et la PR‑AUC globale se ramène exactement à la PR‑AUC dans `op_03`.
2. **Le signal est un profil de compte.** Les comptes qui ne font que des `op_05` et des `op_03` fraudent à 98 %, et le modèle les
   reconnaît **sans aucune étiquette**, à partir du seul comportement observé.
3. **Ailleurs, les étiquettes sont quasi imprévisibles.** C'est ce qui explique que 9 modèles, de la régression logistique au GRU,
   finissent à égalité, qu'une règle à deux conditions arrive à 0,003 du modèle final sur la validation finale, et que le haut du
   classement de la compétition plafonnait autour de 0,355.
4. **Le modèle a une vraie valeur là où il est sûr** : 99,7 % de précision sur les 0,5 % de transactions les mieux classées, des
   seuils qui tiennent dans le temps, et un score stable sur 31 périodes.
5. **Ses limites sont chiffrées** : il repose sur une seule famille de variables ; il perd 0,03 de PR‑AUC sans historique ; il est
   partiellement contournable par camouflage ; et au‑delà de sa poche sûre, il ne fait pas mieux que le hasard.

### Limites

- **Données simulées.** Les conclusions décrivent le générateur de DATATOUR, pas un vrai opérateur. Les opérations anonymisées
  empêchent d'utiliser la connaissance métier.
- **Information absente.** Pas d'appareil, de localisation, d'heure exacte ni de données KYC, qui sont en pratique les meilleurs
  signaux pour les comptes normaux.
- **Coûts inconnus.** Les budgets d'alerte (A5) et l'asymétrie des coûts (A8) sont des hypothèses.

### Prochaines étapes

- **Phase 2 : simulation de déploiement sur `test.csv`** (périodes 106–143, sans étiquettes). Scorer période par période avec le
  modèle figé, suivre la dérive des variables, le volume d'alertes et la stabilité des scores, et comparer un modèle figé à un
  modèle réentraîné régulièrement. *(En cours de conception.)*
- **Durcir le modèle contre le camouflage** : proportions d'opérations sur une fenêtre glissante, soldes relatifs, test
  adversarial systématique.
- **Apprentissage actif** : envoyer aux analystes une partie des transactions incertaines pour obtenir des étiquettes là où le modèle en manque.

---

## 15. Reproduire le projet

### Structure du dépôt

```
.
├── notebook.ipynb      # tout le projet, exécuté (EDA → modélisation → interprétabilité → robustesse)
├── figures/            # 23 figures générées par le notebook (NN_<sujet>.png)
├── data/
│   └── README.md       # comment obtenir train.csv / test.csv (non versionnés)
├── pyproject.toml      # dépendances (gérées avec uv)
├── uv.lock             # versions exactes, pour une reproduction à l'identique
├── requirements.txt    # mêmes versions, pour pip
└── .python-version     # Python 3.13
```

### Installation et exécution

```bash
git clone https://github.com/asClement/mobile-money-fraud-detection.git
cd mobile-money-fraud-detection
uv sync                      # crée .venv avec les versions exactes de uv.lock
# placer train.csv dans data/ (voir data/README.md)
```

Ouvrir `notebook.ipynb` avec le noyau `.venv`, exécuter la cellule *Environnement*, puis « Run all ». Sans uv :
`python -m venv .venv`, activer l'environnement, puis `pip install -r requirements.txt`.

- **Durée :** ≈ 20 minutes sur 2 cœurs CPU ; aucun GPU nécessaire. Le benchmark (≈ 10 min) et les tests de robustesse sont les étapes les plus longues.
- **Reproductibilité :** graine fixe (`SEED = 42`), versions figées (numpy 2.5.5, pandas 3.1.2, scikit‑learn 1.9.1, lightgbm 4.7.0,
  xgboost 3.4.1, catboost 1.2.10, shap 0.54.1, torch 2.15.0). Les résultats peuvent varier à la 4ᵉ décimale selon la machine.
- **Mémoire :** ≈ 4 Go de RAM recommandés (le tenseur de séquences des GRU occupe à lui seul ≈ 300 Mo).

---

## 16. Références

- **[R1]** GSMA (2026). *State of the Industry Report on Mobile Money 2026.* https://www.gsma.com/sotir/
- **[R2]** Lopez‑Rojas, E. A., Elmir, A. & Axelsson, S. (2016). *PaySim: A financial mobile money simulator for fraud detection.* EMSS.
- **[R3]** Saito, T. & Rehmsmeier, M. (2015). *The Precision‑Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets.* PLOS ONE 10(3).
- **[R4]** Lundberg, S. M. & Lee, S.‑I. (2017). *A Unified Approach to Interpreting Model Predictions.* NeurIPS.
- **[R5]** Ke, G. et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS.
- **[R6]** Chen, T. & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* KDD.
- **[R7]** Prokhorenkova, L. et al. (2018). *CatBoost: unbiased boosting with categorical features.* NeurIPS.
- **[R8]** Dal Pozzolo, A. et al. (2018). *Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy.* IEEE TNNLS 29(8).
- **[R9]** Cho, K. et al. (2014). *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation.* EMNLP.
- **[R10]** Grinsztajn, L., Oyallon, E. & Varoquaux, G. (2022). *Why do tree‑based models still outperform deep learning on tabular data?* NeurIPS Datasets & Benchmarks.

---

**Auteur :** Clément — Licence en Intelligence Artificielle & Big Data, École Polytechnique de Lomé · [GitHub](https://github.com/asClement)

*Données : compétition DATATOUR 2026, Data Afrique Hub. Elles ne sont pas redistribuées dans ce dépôt.*
