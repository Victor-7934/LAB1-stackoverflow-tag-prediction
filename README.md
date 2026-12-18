# Prédiction de tags Stack Overflow à partir du titre

TP1 « From PoC to Prod » : à partir du **titre** d'une question Stack Overflow, prédire ses tags parmi les **50 plus fréquents** (classification multi-label).

## En bref

À partir du titre d'une question, le modèle propose ses tags (`python`, `html`, `sql`…) parmi 50 possibles. Le projet est en ligne : [interface](https://stackoverflow-tags-ui.onrender.com) et [API](https://stackoverflow-tags-api-cu9y.onrender.com/docs).

1. **Modèles :** TF-IDF + régression logistique et DistilBERT obtiennent des résultats proches ; le TF-IDF, plus léger, est retenu.
2. **API (FastAPI) :** reçoit une question ou un fichier, renvoie les tags.
3. **Interface (Streamlit) :** choix et comparaison des modèles, seuil réglable, performances.
4. **Mise en ligne (Render) :** API et interface accessibles par un lien public.
5. **Quatre modèles au choix :** la même recette, entraînée sur 25, 50, 75 ou 100 % des questions.
6. **Nouvelles données :** environ 22 000 vraies questions récupérées par l'API de Stack Overflow.
7. **Réentraînement automatique :** chaque lundi, les modèles sont réentraînés, et remplacés seulement si le gain atteint 0,5 point.

Nouvelles questions → réentraînement → comparaison → pull request → `main` → site à jour

Premier réentraînement (18/12/2026), ancien et nouveau modèle notés sur les mêmes 5 508 questions de test ([détail](https://github.com/Victor-7934/LAB1-stackoverflow-tag-prediction/pull/2)) :

| | Avant | Après |
|---|---|---|
| Questions d'entraînement | 3 687 | **21 238** |
| precision@1 (le premier tag proposé est juste) | 46,8 % | **63,9 %** |
| micro-F1 | 32,7 % | **44,2 %** |

**Limites :**

- Les 50 tags ont été choisis au départ : des tags plus récents comme `flutter` ou `rust` ne sont jamais proposés.
- L'hébergement gratuit s'endort après 15 min sans visite ; le réveil prend environ une minute.
- DistilBERT n'est pas en ligne : il ne tient pas dans la mémoire du plan gratuit.
- Chaque remplacement des modèles ajoute environ 100 Mo à l'historique du dépôt.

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
| `collecte.py` | Récupère de vraies questions et leurs tags par l'API de Stack Overflow |
| `train.py` | Réentraîne les modèles TF-IDF avec les nouvelles données, et les remplace s'ils sont meilleurs |
| `data/nouvelles/` | Nouvelles questions à ajouter à l'entraînement ([formats acceptés](data/nouvelles/README.md)) |
| `.github/workflows/reentrainement.yml` | Réentraînement automatique du lundi |
| `results/` | Métriques sur le jeu de test et scores du modèle TF-IDF |
| `app/predictor.py` | Chargement des modèles exportés et prédiction (même interface pour TF-IDF et DistilBERT) |
| `app/api.py` | API FastAPI : prédiction pour une question ou un fichier entier |
| `app/client.py` | Client HTTP de l'API (utilisé par l'interface) |
| `streamlit_app.py` | Interface web Streamlit |
| `tests/` | Tests de l'API, de l'interface et du réentraînement |

Les modèles entraînés (`models/`) ne sont pas versionnés, sauf les TF-IDF (13 à 36 Mo chacun, servis par l'API déployée) : le DistilBERT fait 255 Mo, il est recréé par le notebook 03. Le notebook 02 documente le choix du modèle TF-IDF ; le relancer remplace le modèle `tfidf` par sa version entraînée sur les seules données d'origine (`python train.py --force` rétablit l'ensemble).

## Résultats sur les données d'origine (jeu de test, 922 posts)

| Modèle | precision@1 | micro-F1 | macro-F1 | Entraînement |
|---|---|---|---|---|
| TF-IDF + régression logistique | 0,647 | **0,527** | **0,515** | ~20 s |
| DistilBERT fine-tuné | **0,660** | 0,522 | 0,478 | ~5 min (GPU T4, Colab) / ~45 min (CPU) |

Les deux modèles sont à égalité aux erreurs statistiques près. Le TF-IDF est retenu : beaucoup plus rapide, léger et interprétable. DistilBERT est un peu meilleur sur le premier tag proposé, le TF-IDF sur les tags rares.

### Effet du nombre de questions d'entraînement

Même recette TF-IDF, entraînée sur une part croissante des questions d'origine :

| Modèle | Questions d'entraînement | precision@1 | micro-F1 | macro-F1 |
|---|---|---|---|---|
| `tfidf_25` | 922 | 0,561 | 0,451 | 0,417 |
| `tfidf_50` | 1 844 | 0,620 | 0,495 | 0,496 |
| `tfidf_75` | 2 765 | 0,644 | 0,515 | 0,506 |
| `tfidf` (par défaut) | 3 687 | 0,647 | 0,527 | 0,515 |

Ces résultats sont ceux des données d'origine ; les métriques à jour après réentraînement sont dans `results/` et dans l'interface.

## Réentraînement hebdomadaire

Chaque lundi matin, GitHub Actions :

1. récupère les questions posées sur Stack Overflow depuis la dernière collecte (`collecte.py`), en plus des CSV déposés à la main dans `data/nouvelles/` sur la branche `main` ; s'il n'y a rien de nouveau, s'arrête ;
2. réentraîne les quatre modèles TF-IDF sur les données d'origine et toutes les nouvelles ;
3. note l'ancien et le nouveau modèle `tfidf` **sur les mêmes questions de test** : les 922 d'origine, plus une nouvelle question sur cinq, jamais utilisée à l'entraînement ;
4. si la precision@1 **et** le micro-F1 progressent d'au moins 0,5 point, et que les tests passent : ouvre une pull request sur `main` avec le tableau comparatif et la fusionne. Render redéploie alors l'API. Sinon, `main` ne change pas et la comparaison reste lisible dans l'onglet *Actions*.

Le jeu de test grandit avec les données : d'une semaine à l'autre, les métriques affichées peuvent baisser alors que le modèle progresse. Seule la comparaison de la pull request, faite sur les mêmes questions, dit si le modèle est meilleur. La liste des 50 tags, elle, ne change pas.

Si le nouveau modèle n'est pas retenu, les questions collectées ne sont pas gardées : la collecte suivante les reprend, avec celles de la semaine écoulée.

- **Collecter soi-même :** `python collecte.py` (depuis la dernière collecte) ou `python collecte.py --jours 90`. L'API est gratuite et sans compte, jusqu'à 300 requêtes de 100 questions par jour. Une clé facultative (variable `STACK_API_KEY`, ou secret GitHub du même nom) augmente cette limite.
- **Licence :** les questions viennent de Stack Overflow, sous licence CC BY-SA ; la colonne `link` des fichiers collectés renvoie à chaque source.
- **Lancer sans attendre lundi :** onglet *Actions > Réentraînement hebdomadaire > Run workflow*, ou `python train.py --dry-run` en local pour voir la comparaison sans rien remplacer.
- **Réglage requis sur GitHub :** *Settings > Actions > General > Allow GitHub Actions to create and approve pull requests*.
- **Pas d'étape d'approbation :** GitHub interdit à l'auteur d'une pull request de l'approuver lui-même. Le workflow la fusionne donc directement ; ce sont la comparaison et les tests qui tiennent lieu de validation.
- GitHub suspend les workflows planifiés d'un dépôt public après 60 jours sans activité ; ils se réactivent dans l'onglet *Actions*.

## Lancer le projet

```powershell
python -m venv .venv
.venv\Scripts\activate          # Linux / macOS : source .venv/bin/activate
pip install -r requirements-dev.txt
```

Toutes les commandes ci-dessous supposent le `.venv` activé. `scikit-learn` est figé en 1.8 : c'est la version qui a sauvegardé le modèle TF-IDF, une autre version peut donner des prédictions différentes.

Puis exécuter les notebooks dans l'ordre : 01, 02, 03.

Le notebook 03 (DistilBERT) peut tourner sur **Google Colab** avec un GPU : *Fichier > Importer un notebook*, puis *Exécution > Modifier le type d'exécution > GPU T4*, puis *Tout exécuter*. Il clone ce dépôt et écrit checkpoints, modèle exporté et métriques dans `MyDrive/stackoverflow-tags/`. Si la session est coupée, relancer les cellules reprend l'entraînement depuis le checkpoint de reprise (`last.pt`). Récupérer ensuite `models/distilbert_tags/` dans le dossier local `models/`.

## API

Nécessite les modèles exportés dans `models/` (`tfidf_*.joblib` et/ou `distilbert_tags/`). Depuis la racine du projet :

```bash
uvicorn app.api:app --reload
```

Documentation interactive : http://127.0.0.1:8000/docs

| Route | Rôle |
|---|---|
| `GET /health` | État du serveur et modèles chargés |
| `GET /models` | Pour chaque modèle : description, seuil, liste des 50 tags, modèle par défaut, métriques sur le jeu de test |
| `POST /predict` | Une question : `{"title": "...", "model": "tfidf", "top_k": 3}` |
| `POST /predict/batch` | Un fichier (champ `file`) : CSV avec une colonne `title` (séparateur `,` `;` ou tabulation, autres colonnes conservées) ou `.txt` avec un titre par ligne. Champs `model` et `top_k` optionnels. `?format=csv` renvoie un CSV avec les colonnes `predicted_tags` et `top_tags` |

`model` vaut `tfidf` par défaut (le modèle retenu) ; autres valeurs : `tfidf_75`, `tfidf_50`, `tfidf_25`, `distilbert`. `threshold` (optionnel, entre 0 et 1, pour `/predict` comme pour `/predict/batch`) remplace le seuil de décision du modèle, choisi sans toucher au jeu de test (validation croisée pour les TF-IDF, jeu de validation pour DistilBERT) ; la réponse indique le seuil utilisé. Chaque prédiction renvoie `tags` (score ≥ seuil du modèle, au moins le plus probable) et `top` (les `top_k` tags les plus probables avec leur score). Limites : titre de 300 caractères, fichier de 5 Mo et 5 000 lignes.

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"title": "Segmentation fault when using malloc in a loop"}'
curl -X POST "http://127.0.0.1:8000/predict/batch?format=csv" -F "file=@questions.csv" -F "model=distilbert"
```

## Interface web (Streamlit)

L'interface n'embarque aucun modèle : elle appelle l'API, qui doit donc tourner. Dans un second terminal :

```bash
streamlit run streamlit_app.py
```

Puis http://localhost:8501. Onglet *Une question* : tags prédits et probabilités des `top_k` tags (barre foncée et ✓ = tag retenu, pointillés = seuil du modèle), avec un mode *Comparer* pour mettre plusieurs modèles côte à côte. Onglet *Un fichier de questions* : envoi d'un CSV / .txt, tableau des résultats et téléchargement du CSV. L'URL de l'API se change avec la variable d'environnement `API_URL` (par défaut `http://127.0.0.1:8000`).

## Déploiement sur Render

[`render.yaml`](render.yaml) décrit deux services web gratuits : l'API (`stackoverflow-tags-api`) et l'interface (`stackoverflow-tags-ui`). Sur [render.com](https://render.com) : *New > Blueprint*, choisir ce dépôt et la branche `main`, valider. Les deux services sont construits et lancés, chacun avec son adresse publique :

- Interface : https://stackoverflow-tags-ui.onrender.com
- API : https://stackoverflow-tags-api-cu9y.onrender.com (documentation : [`/docs`](https://stackoverflow-tags-api-cu9y.onrender.com/docs))

- **L'API en ligne ne sert que les quatre modèles TF-IDF.** Le plan gratuit offre 512 Mo de RAM, et DistilBERT avec torch ne tient pas dedans. Les TF-IDF sont les seuls modèles versionnés dans git (`models/tfidf_*.joblib`), et l'API s'installe sans torch avec `requirements-api.txt`.
- **L'interface appelle l'API par son adresse publique**, donnée par la variable `API_URL` dans `render.yaml`. Le nom `stackoverflow-tags-api` étant déjà pris sur Render, l'API a reçu le suffixe `-cu9y`. Si elle est recréée sous un autre nom, corriger `API_URL` dans *Environment* du service `stackoverflow-tags-ui`.
- **Plan gratuit :** un service s'endort après 15 min sans requête. La première visite suivante prend environ une minute, le temps du réveil.

Dépendances : `requirements-api.txt` (API, sans torch), `requirements-ui.txt` (interface) ; `requirements.txt` réunit les deux et ajoute torch, transformers et matplotlib pour tout faire en local.

## Tests

`python -m pytest` : API (dont la reproduction des métriques de chaque modèle), collecte, réentraînement et interface Streamlit (lancée contre une vraie API).

## Notes

Sous Windows avec un environnement conda non activé, la première cellule du notebook 02 ajoute `Library\bin` au `PATH`, sans quoi scikit-learn / scipy (MKL) peuvent faire planter le kernel.
