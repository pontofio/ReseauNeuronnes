# Prédiction de la qualité du vin rouge par réseaux de neurones

**Binôme :** Fiona Pontoparia · Benoit Serrain  
**Formation :** Promeo FA27 INFO — Automatique et Réseaux de neurones  
**Date de rendu :** 3 décembre 2026  

---

## 1. Le jeu de données
Nous avons utilisé le **Wine Quality Dataset** (Kaggle), qui regroupe **1 143 échantillons** de vins rouges décrits par **11 variables physico-chimiques** en entrée (acidité fixe et volatile, acide citrique, sucre résiduel, chlorures, dioxyde de soufre libre et total, densité, pH, sulfates et alcool).

* **Préparation :** Suppression de la colonne inutile `Id`, séparation stratifiée en trois ensembles (60 % entraînement, 20 % validation, 20 % test), puis normalisation calculée **uniquement sur l'entraînement** pour éviter toute fuite de données.
* **Particularité :** Les classes sont très déséquilibrées : les notes **5 et 6 représentent plus de 80 % des vins**, alors que les notes extrêmes (3, 4 et 8) sont très rares (et le jeu contient quelques lignes doublons).

## 2. La question posée
> *Peut-on prédire la qualité d'un vin rouge (note de 3 à 8) uniquement à partir de ses mesures physico-chimiques ?*

C'est une **classification multi-classe** à 6 classes, où le hasard pur donne **16,7 %** d'accuracy.

## 3. Méthodologie et résultat principal
Nous avons entraîné un premier réseau PyTorch de référence (2 couches cachées de 32 neurones, activation `ReLU`, fonction de coût `CrossEntropyLoss`, descente de gradient SGD avec taux d'apprentissage `lr = 0.1` sur 10 époques) qui atteint **55,9 %** en validation. Nous avons ensuite comparé **trois variantes** en ne changeant qu'un seul réglage à la fois (activation, taux d'apprentissage, taille) :

| Modèle | Paramètre modifié | Accuracy (Validation) | Coût final | Réglages (poids + biais) |
| :--- | :--- | :---: | :---: | :---: |
| **Base** | *Référence (`ReLU`, 32 neurones, `lr = 0.1`)* | 55,9 % | 0,999 | 1 638 |
| **Variante 1** | Activation `Sigmoïde` | 42,4 % | 1,185 | 1 638 |
| **Variante 2** | Taux d'apprentissage `lr = 0.05` | 53,3 % | 1,131 | 1 638 |
| **Variante 3** | Taille : **128 neurones** par couche | **58,5 %** | **0,934** | 18 822 |

* **Résultat final (jeu de test, évalué une seule fois) :** Notre meilleur modèle (**Variante 3**) obtient **60,7 % d'accuracy**, ce qui montre une bonne généralisation sans sur-apprentissage, mais seulement **0,266 de macro F1**. La note 5 est la mieux reconnue (recall **84,5 %**, precision **63,6 %**, F1 **0,726**), suivie de la note 6 (recall **54,8 %**, precision **57,3 %**, F1 **0,560**), tandis que les notes rares (3, 4 et 8) restent à **0 %**.

## 4. Ce que nous avons appris
* **Sur l'entraînement :** `ReLU` fonctionne bien mieux que la `Sigmoïde`, qui s'aplatit quand `|z|` est grand et écrase la pente (gradient), bloquant l'apprentissage dès l'époque 2. Avec `lr = 0.05`, le pas de descente de gradient est trop petit pour converger autant en 10 époques. Enfin, passer à 128 neurones (18 822 poids et biais) améliore le score sans sur-apprentissage et reste quasi instantané.
* **Sur l'évaluation et les erreurs :** La matrice de confusion montre que les erreurs hors diagonale concernent surtout les notes voisines (6 prédit 5 : 38 fois ; 7 prédit 6 : 19 fois ; 5 prédit 6 : 15 fois) et prouve que **l'accuracy seule est trompeuse** sans regarder la **precision**, le **recall** et le **F1**. Pour réduire son coût global, le réseau se rabat sur les classes majoritaires et généralise mal sur les notes rares.
* **Pistes d'amélioration :** Pondérer les classes rares dans `CrossEntropyLoss` (`weight`), tester plus d'époques, supprimer les doublons avant la séparation ou regrouper les notes en 3 catégories (moyen, bon, très bon).
