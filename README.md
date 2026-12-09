# Prédiction de tags Stack Overflow à partir du titre

TP1 « From PoC to Prod » : à partir du **titre** d'une question Stack Overflow, prédire ses tags parmi les **50 plus fréquents** (classification multi-label).

## Contenu

| Fichier | Rôle |
|---|---|
| `01_exploration.ipynb` | Exploration des données, nettoyage, choix des 50 tags cibles, découpage train / val / test |
| `02_model_tfidf_logreg.ipynb` | Modèle classique : TF-IDF (mots + caractères) + régression logistique One-vs-Rest |
| `03_model_finetuning_distilbert.ipynb` | Fine-tuning de `distilbert-base-uncased` et comparaison avec le modèle 02 |
| `text_utils.py` | Fonctions partagées : tokenisation, métriques multi-label, style des graphiques |
| `stackoverflow_posts (1).csv` | Données brutes (une ligne par couple post / tag) |
| `data/posts.csv` | Données préparées par le notebook 01 (un post par ligne, tags cibles, split) |
| `data/top_tags.json` | Liste ordonnée des 50 tags cibles et leurs identifiants |
| `results/` | Métriques sur le jeu de test et scores du modèle TF-IDF |

Les modèles entraînés (`models/`) ne sont pas versionnés : le DistilBERT fait 255 Mo. Ils sont recréés en exécutant les notebooks 02 et 03.

## Résultats (jeu de test, 922 posts)

| Modèle | precision@1 | micro-F1 | macro-F1 | Entraînement |
|---|---|---|---|---|
| TF-IDF + régression logistique | 0,647 | **0,527** | **0,515** | ~20 s |
| DistilBERT fine-tuné | **0,660** | 0,522 | 0,478 | ~5 min (GPU T4, Colab) / ~45 min (CPU) |

Les deux modèles sont à égalité aux erreurs statistiques près. Le TF-IDF est retenu : beaucoup plus rapide, léger et interprétable. DistilBERT est un peu meilleur sur le premier tag proposé, le TF-IDF sur les tags rares.

## Lancer le projet

```bash
pip install -r requirements.txt
```

Puis exécuter les notebooks dans l'ordre : 01, 02, 03.

Le notebook 03 (DistilBERT) peut tourner sur **Google Colab** avec un GPU : *Fichier > Importer un notebook*, puis *Exécution > Modifier le type d'exécution > GPU T4*, puis *Tout exécuter*. Il clone ce dépôt et écrit checkpoints, modèle exporté et métriques dans `MyDrive/stackoverflow-tags/`. Si la session est coupée, relancer les cellules reprend l'entraînement depuis le checkpoint de reprise (`last.pt`). Récupérer ensuite `models/distilbert_tags/` dans le dossier local `models/`.

Sous Windows avec un environnement conda non activé, la première cellule du notebook 02 ajoute `Library\bin` au `PATH`, sans quoi scikit-learn / scipy (MKL) peuvent faire planter le kernel.
