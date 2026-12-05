# EcoVision – Classification des déchets par intelligence artificielle

Projet de Machine Learning – ISI Médenine – 3ème Licence Sciences de l’Informatique – AU 2026/2027

**Groupe :** Wejdan Atoui, Louay Boussaida
**Encadrement :** Rim Neji

## 1. Présentation

EcoVision est une application qui reconnaît le type d’un déchet à partir d’une photo, afin d’aider au tri sélectif.
Le modèle classe chaque image dans l’une des 6 catégories suivantes : `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`.

L’application web est réalisée avec Streamlit. Elle affiche la catégorie prédite, le niveau de confiance, le top 3 des probabilités, et un avertissement lorsque la confiance est inférieure à 60 %.

## 2. Données

- **Dataset :** TrashNet (images de déchets en 6 classes), utilisé sur Kaggle.
- **Découpage :** 70 % entraînement, 15 % validation, 15 % test (stratifié par classe).
- **Test externe :** images extraites d’un jeu Hugging Face (dossier `test_hf/`), pour évaluer le modèle hors du dataset d’origine.
- Les fichiers `train-*.parquet` et `validation-*.parquet` contiennent les données Hugging Face dont sont extraites ces images.

## 3. Méthode

1. **CNN construit from scratch** : 4 blocs (Conv2D, BatchNormalization, ReLU, MaxPooling), puis pooling global, Dropout, couche dense et Softmax. Il sert de modèle de référence.
2. **Transfer learning avec MobileNetV2** (pré-entraîné sur ImageNet) : phase 1 avec backbone gelé, puis fine-tuning des dernières couches.
3. **Optimisation** : augmentation de données plus forte, label smoothing, pondération des classes, fine-tuning plus profond, et test de la test-time augmentation (TTA) en option (`tta=False` par défaut), non retenue dans les résultats finaux.
4. **EfficientNetB0** : second backbone testé avec les mêmes leviers. C’est le meilleur modèle, utilisé par l’application.

Le meilleur modèle est choisi sur le F1 macro de validation. Le jeu de test sert uniquement à rapporter le résultat final.

## 4. Résultats

Jeu de test (sans TTA) :

| Modèle | Accuracy | F1 macro |
|---|---|---|
| A – MobileNetV2 (augmentation moyenne) | 88,4 % | 0,877 |
| B – MobileNetV2 optimisé | 88,2 % | 0,871 |
| **C – EfficientNetB0 optimisé (modèle final)** | **92,6 %** | **0,923** |

*(À noter : une exécution comparative précédente de C a donné 91,3 % d'accuracy et 0,907 de F1.)*

Test externe (`test_hf/`) : 32 images correctement classées sur 39 (environ 82 %). Les erreurs concernent surtout les classes `metal` et `trash`.

Les détails sont dans le dossier `resultats/` : tableau comparatif, courbes d’apprentissage, matrice de confusion, images mal classées, captures de l’application.

## 5. Structure du projet

```
.
├── app.py                          # Application Streamlit
├── C_effnetb0_opt.keras            # Modèle final (EfficientNetB0)
├── class_names.json                # Noms des 6 classes
├── requirements.txt                # Dépendances Python
├── ecovision-kaggle.ipynb          # Notebook 1 : CNN et MobileNetV2
├── ecovision_optimisation.ipynb    # Notebook 2 : optimisation et EfficientNetB0
├── evaluate_folder.py              # Évaluation sur un dossier d'images (test externe)
├── extract_hf.py                   # Extraction des images de test depuis les fichiers parquet
├── extract_trash.py                # Extraction des images de la classe trash
├── restore_images.py               # Restauration d'images manquantes dans test_hf/
├── cnn_base_best.keras             # CNN from scratch (référence)
├── mobilenet_phase1.keras          # MobileNetV2, phase 1 (backbone gelé)
├── mobilenet_finetuned_best.keras  # MobileNetV2, fine-tuning
├── ecovision_model.keras           # Première version du modèle de l'application
├── test_hf/                        # Images de test externe (1 dossier par classe)
├── mes_photos/                     # Photos personnelles pour tester le modèle
├── hors_domaine_garbage/           # Images hors des 6 classes
├── resultats/                      # Résultats, figures et captures
└── resultats_test.csv              # Résultats détaillés du test externe
```

## 6. Installation

Prérequis : Python 3.10 ou plus récent.

```bash
# 1. (optionnel) créer un environnement virtuel
python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate

# 2. installer les dépendances
pip install -r requirements.txt
```

## 7. Exécution

### Lancer l’application

Depuis le dossier du projet (là où se trouvent `app.py` et `C_effnetb0_opt.keras`) :

```bash
streamlit run app.py
```

Ouvrir ensuite l’adresse affichée dans le terminal (en général `http://localhost:8501`), puis envoyer une photo de déchet (jpg, jpeg ou png).

### Évaluer le modèle sur un dossier d’images

```bash
python evaluate_folder.py
```

Le script parcourt les images de `test_hf/`, applique le modèle et enregistre les résultats dans un fichier CSV.

### Réexécuter les notebooks

Les notebooks ont été exécutés sur **Kaggle** avec un GPU :

1. Importer le notebook sur Kaggle.
2. Ajouter le dataset TrashNet via *Add Input*.
3. Activer le GPU (*Settings > Accelerator*).
4. Adapter la variable `DATA_DIR` si le chemin du dataset est différent, puis exécuter toutes les cellules.

## 8. Limites et perspectives

- Dataset de taille modeste, déséquilibré (classe `trash` moins représentée) et photos sur fond souvent uniforme.
- Écart entre le test TrashNet (92,6 %) et le test externe (environ 82 %).
- Perspectives : ajouter des photos en conditions réelles, enrichir les données, détecter plusieurs objets sur une même image, proposer une version mobile.

## 9. Références

- TrashNet : Thung et Yang, *Classification of Trash for Recyclability Status* (2016).
- MobileNetV2 : Sandler et al. (2018).
- EfficientNet : Tan et Le (2019).
- ImageNet (pré-entraînement).
- Documentation TensorFlow/Keras, scikit-learn et Streamlit.
