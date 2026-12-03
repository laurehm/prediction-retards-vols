# Peut-on prédire les retards de vols avant le décollage ?

Projet de machine learning réalisé pendant mon Master 2 Langages et Programmation (Université Paris Cité) : prédire, à partir des seules informations connues **avant** le décollage, si un vol arrivera avec au moins 15 minutes de retard.

## Données

- [Flight data 2024](https://www.kaggle.com/datasets/hrishitpatil/flight-data-2024) (Kaggle) : 1 ligne = 1 vol, environ 7 millions de vols et 35 colonnes.
- Après suppression des vols annulés ou déviés : 6 965 267 vols.
- Le fichier CSV n'est pas inclus dans ce dépôt (trop volumineux). Télécharge-le sur Kaggle et place `flight_data_2024.csv` à la racine.
- Part de vols en retard (≥ 15 minutes) : 20,8 %.

## Méthode

1. **Cible binaire** : `late = 1` si le retard à l'arrivée est supérieur ou égal à 15 minutes.
2. **Variables utilisées** : mois, jour de la semaine, durée prévue du vol, distance, heure de départ prévue (convertie en minutes), compagnie, aéroport de départ, aéroport d'arrivée.
3. **Fuite de données évitée** : les variables qui ne sont connues qu'après le départ (`dep_delay`, `taxi_out`, `arr_time`, `weather_delay`, `carrier_delay`, etc.) sont exclues, puisque l'objectif est de prédire avant le décollage.
4. **Prétraitement** : encodage one-hot des variables catégorielles, variables numériques conservées telles quelles (`ColumnTransformer`).
5. **Modèle** : régression logistique (scikit-learn) avec pondération des classes (`class_weight="balanced"`), dans un `Pipeline`.
6. **Découpage** : 60 % entraînement, 20 % validation, 20 % test, stratifié sur la cible.
7. **Choix du seuil de décision** sur le jeu de validation, en maximisant le F1 (seuil retenu : 0,45). Le jeu de test n'est utilisé qu'une seule fois, pour l'évaluation finale.

## Résultats (jeu de test, 1 393 054 vols)

| Mesure | Valeur |
|---|---|
| Accuracy | 0,52 |
| AUC ROC | 0,64 |
| Retards : précision / rappel / F1 | 0,27 / 0,73 / 0,39 |
| Vols à l'heure : précision / rappel / F1 | 0,87 / 0,47 / 0,61 |

Matrice de confusion : 212 591 retards détectés, 77 404 retards manqués, 587 939 fausses alertes.

Le modèle favorise le **rappel** sur les retards : il en détecte la plupart, au prix de nombreuses fausses alertes. C'est un choix de seuil, pas un hasard : à 0,45, le F1 est maximal sur la validation.

Variables qui pèsent le plus (somme des coefficients en valeur absolue) : aéroport de départ, aéroport d'arrivée, compagnie. Parmi les variables numériques, l'heure de départ prévue est la plus corrélée au retard (corrélation de Pearson d'environ 0,10) : plus le vol est tardif dans la journée, plus il a de chances d'être en retard.

## Limites et pistes

- Un AUC de 0,64 est modeste : sans la météo, le trafic ou l'historique de l'avion, les informations disponibles avant le décollage expliquent peu le retard.
- Le découpage est **aléatoire**. Un découpage par date (entraîner sur les premiers mois, tester sur les derniers) serait plus réaliste pour un usage réel.
- Un modèle plus flexible (arbres boostés, par exemple) et des variables supplémentaires (météo, retard du vol précédent du même appareil) sont les pistes les plus directes.

## Lancer le projet

```bash
pip install -r requirements.txt
# placer flight_data_2024.csv à la racine du dépôt
python predict_delays.py
```

L'entraînement porte sur plusieurs millions de lignes et peut prendre quelques minutes.

## Contenu du dépôt

- `predict_delays.py` : nettoyage, entraînement, choix du seuil et évaluation.
- `docs/presentation.pdf` : présentation du projet (diapositives).
