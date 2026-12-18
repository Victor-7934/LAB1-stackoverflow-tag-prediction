"""Réentraîne les modèles TF-IDF avec les nouvelles données, et ne les remplace que s'ils sont meilleurs.

Lancer :  python train.py              réentraîne si data/nouvelles/ a changé ; remplace les modèles si c'est mieux
          python train.py --dry-run    compare sans rien écrire dans models/ ni results/
          python train.py --force      réentraîne et remplace sans condition (initialisation)

Exécuté chaque lundi par .github/workflows/reentrainement.yml.

Les nouvelles questions se déposent en CSV dans data/nouvelles/, dans un de ces deux formats :
  - une ligne par question : question (ou title), tag1, tag2, ...
  - une ligne par couple question / tag, comme les données d'origine : post_id, tag_name, title
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import MultiLabelBinarizer

from text_utils import best_threshold, multilabel_report, tokenize

SEED = 42
NEW_DIR = Path("data/nouvelles")
MAIN = "tfidf"   # modèle principal : c'est lui qui décide du remplacement
# Même recette pour tous : seule change la part des questions d'entraînement utilisée
MODELS = {"tfidf": (1.0, "tfidf_logreg.joblib"), "tfidf_75": (0.75, "tfidf_75.joblib"),
          "tfidf_50": (0.50, "tfidf_50.joblib"), "tfidf_25": (0.25, "tfidf_25.joblib")}
DECIDING = ["precision@1", "micro_f1"]   # les deux doivent progresser pour remplacer le modèle...
MIN_GAIN = 0.005                         # ... d'au moins 0,5 point : un gain plus petit peut être dû au hasard
LABELS = {"precision@1": "Précision@1", "micro_f1": "Micro-F1", "macro_f1": "Macro-F1"}


# ------------------------------------------------------------------------------ données
def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")


def new_files(new_dir: Path = NEW_DIR) -> dict[str, str]:
    """Nom -> empreinte du contenu (indépendante des fins de ligne Windows / Linux)."""
    return {p.name: hashlib.sha256(_text(p).encode()).hexdigest()[:16] for p in sorted(new_dir.glob("*.csv"))}


def read_new(path: Path) -> pd.DataFrame:
    """Colonnes title et tags (liste), quel que soit le format du fichier."""
    text = _text(path)
    header = text.split("\n", 1)[0]
    df = pd.read_csv(io.StringIO(text), sep=max(",;\t", key=header.count), dtype=str, keep_default_na=False)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns={"question": "title"})
    tag_cols = [c for c in df.columns if c.startswith("tag") and c[3:].isdigit()]
    if {"post_id", "tag_name", "title"} <= set(df.columns):
        out = df.groupby("post_id", sort=False).agg(title=("title", "first"), tags=("tag_name", list))
    elif "title" in df.columns and tag_cols:
        out = pd.DataFrame({"title": df.title, "tags": df[tag_cols].values.tolist()})
    else:
        raise ValueError(f"{path} : colonnes attendues « question, tag1, tag2... » ou "
                         f"« post_id, tag_name, title » (trouvées : {list(df.columns)})")
    out["tags"] = out.tags.apply(lambda ts: [t.strip().lower() for t in ts if t.strip()])
    out["title"] = out.title.str.strip()
    return out[(out.title != "") & (out.tags.str.len() > 0)].reset_index(drop=True)


def _key(title: str) -> str:
    return " ".join(title.lower().split())


def load_dataset(files=None, new_dir: Path = NEW_DIR) -> pd.DataFrame:
    """posts.csv + nouvelles données : title, target (liste de tags cibles), test (bool), origin.

    Une nouvelle question sur cinq part dans le jeu de test, d'après l'empreinte de son titre : elle y reste
    donc à chaque réentraînement, et aucun modèle n'est évalué sur une question qu'il a déjà vue.
    """
    tags = load_tags()
    posts = pd.read_csv("data/posts.csv", keep_default_na=False)
    parts = [pd.DataFrame({"title": posts.title, "target": posts.target_tags.str.split("|"),
                           "test": posts.split == "test", "origin": "origine"})]
    for name in (new_files(new_dir) if files is None else files):
        df = read_new(Path(new_dir) / name)
        is_test = [int(hashlib.sha256(_key(t).encode()).hexdigest(), 16) % 5 == 0 for t in df.title]
        parts.append(pd.DataFrame({"title": df.title, "target": df.tags, "test": is_test, "origin": "nouvelles"}))
    data = pd.concat(parts, ignore_index=True)
    # Une question déjà connue n'est pas reprise : elle pourrait être à la fois dans l'entraînement et le test
    repeated = data.title.map(_key).duplicated() & (data.origin == "nouvelles")
    data = data[~repeated].reset_index(drop=True)
    keep = set(tags)
    data["target"] = data.target.apply(lambda ts: [t for t in ts if t in keep])
    return data


def load_tags() -> list[str]:
    return json.loads(Path("data/top_tags.json").read_text(encoding="utf-8"))["top_tags"]


# ------------------------------------------------------------------------------ modèle
def make_model():
    """Configuration retenue par le notebook 02 : mots + caractères, C=10, balanced."""
    word = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False,
                           ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    return make_pipeline(make_union(word, char),
                         OneVsRestClassifier(LogisticRegression(C=10.0, solver="liblinear", class_weight="balanced")))


def _fit(X, Y, train, held_out=None):
    """Modèle entraîné sur les lignes `train` ; ses probabilités sur `held_out` si demandé (un pli)."""
    model = make_model().fit(X[train], Y[train])
    return model if held_out is None else model.predict_proba(X[held_out])


def fit_all(X, Y, subsets: dict[str, np.ndarray]) -> dict[str, tuple[object, float]]:
    """Pour chaque sous-ensemble : modèle entraîné dessus, et seuil choisi par validation croisée à 5 plis
    (jamais sur le test). Tous les entraînements sont répartis sur les cœurs de la machine."""
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    jobs, folds = [], {}
    for name, idx in subsets.items():
        folds[name] = list(cv.split(idx))
        jobs.append((name, joblib.delayed(_fit)(X, Y, idx)))
        jobs += [(name, joblib.delayed(_fit)(X, Y, idx[tr], idx[va])) for tr, va in folds[name]]
    n_jobs = min(8, os.cpu_count() or 1)   # plafonné : chaque entraînement occupe aussi de la mémoire
    done = joblib.Parallel(n_jobs=n_jobs)(job for _, job in jobs)
    out = {}
    for name, idx in subsets.items():
        model, *parts = [r for (n, _), r in zip(jobs, done) if n == name]
        oof = np.zeros((len(idx), Y.shape[1]))
        for (_, va), p in zip(folds[name], parts):
            oof[va] = p
        out[name] = model, best_threshold(Y[idx], oof)
    return out


def is_better(new: dict, old: dict) -> bool:
    return all(new[k] - old[k] >= MIN_GAIN - 1e-9 for k in DECIDING)


# ------------------------------------------------------------------------------ programme
def report_md(old: dict, new: dict, all_new: dict, by_origin: list, n_train: int, n_test: int, better: bool) -> str:
    pct = lambda v: f"{100 * v:.1f} %".replace(".", ",")
    pts = lambda v: f"{100 * v:+.1f} pt".replace(".", ",")
    lines = [f"**{'Le nouveau modèle est meilleur' if better else 'Pas d’amélioration suffisante : le modèle actuel est conservé'}.**",
             "", f"Les deux modèles sont notés sur les mêmes {n_test} questions de test, "
             "que ni l'un ni l'autre n'a vues à l'entraînement. "
             "Règle : la Précision@1 **et** le Micro-F1 doivent progresser d'au moins 0,5 point.", "",
             "| Métrique | Modèle actuel | Nouveau modèle | Écart |", "|---|---|---|---|"]
    lines += [f"| {l} | {pct(old[k])} | {pct(new[k])} | {pts(new[k] - old[k])} |" for k, l in LABELS.items()]
    lines += ["", "Micro-F1 selon l'origine des questions de test :", "",
              "| Questions | Nombre | Modèle actuel | Nouveau modèle |", "|---|---|---|---|"]
    lines += [f"| {o} | {n} | {pct(a)} | {pct(b)} |" for o, n, a, b in by_origin]
    lines += ["", f"Modèles réentraînés (jusqu'à {n_train} questions) :", "",
              "| Modèle | Questions d'entraînement | Précision@1 | Micro-F1 | Macro-F1 |", "|---|---|---|---|---|"]
    lines += [f"| `{n}` | {m['n_train']} | " + " | ".join(pct(m[k]) for k in LABELS) + " |" for n, m in all_new.items()]
    return "\n".join(lines) + "\n"


def output(**values):
    """Résultat lisible par les étapes suivantes du workflow GitHub Actions."""
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.writelines(f"{k}={v}\n" for k, v in values.items())


def main(argv=None) -> bool:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="remplacer les modèles sans condition")
    ap.add_argument("--dry-run", action="store_true", help="ne rien écrire dans models/ ni results/")
    ap.add_argument("--new-dir", type=Path, default=NEW_DIR)
    ap.add_argument("--report", type=Path, help="fichier Markdown où écrire la comparaison")
    args = ap.parse_args(argv)

    files = new_files(args.new_dir)
    metrics_path = Path("results") / f"{MAIN}_metrics.json"
    known = json.loads(metrics_path.read_text(encoding="utf-8")).get("new_files", {}) if metrics_path.exists() else {}
    if files == known and not args.force:
        msg = "Aucune nouvelle donnée depuis le dernier entraînement : rien à faire."
        print(msg)
        if args.report:
            args.report.write_text(msg + "\n", encoding="utf-8")
        output(improved="false")
        return False

    data, tags = load_dataset(files, args.new_dir), load_tags()
    Y = MultiLabelBinarizer(classes=tags).fit_transform(data.target)
    X, test = data.title.to_numpy(dtype=object), data.test.to_numpy()
    X_test, Y_test = X[test], Y[test]
    # Ordre tiré une fois pour toutes : les questions du modèle 25 % sont aussi dans celui à 50 %, etc.
    order = np.random.default_rng(SEED).permutation(np.flatnonzero(~test))
    print(f"{len(order)} questions d'entraînement, {test.sum()} de test ({len(files)} fichier(s) de nouvelles données)")

    subsets = {name: np.sort(order[:round(part * len(order))]) for name, (part, _) in MODELS.items()}
    bundles, metrics, scores = {}, {}, {}
    for name, (model, t) in fit_all(X, Y, subsets).items():
        part, idx = MODELS[name][0], subsets[name]
        scores[name] = model.predict_proba(X_test)
        bundles[name] = {"model": model, "threshold": t, "tags": tags}
        metrics[name] = {"model": f"TF-IDF + LogReg ({part:.0%} des questions)",
                         **multilabel_report(Y_test, scores[name], t),
                         "n_train": len(idx), "n_test": int(test.sum()), "new_files": files}
        print(f"{name:<9} n={len(idx):<5} seuil={t:.2f} " + "  ".join(f"{k}={metrics[name][k]:.4f}" for k in LABELS))

    better = True
    current = Path("models") / MODELS[MAIN][1]
    if current.exists():
        # Le modèle en service est renoté sur le jeu de test d'aujourd'hui : comparaison à données égales
        bundle = joblib.load(current)
        if bundle["tags"] != tags:
            raise ValueError("Le modèle en service n'a pas la même liste de tags : comparaison impossible")
        old_scores, old_t, new_t = bundle["model"].predict_proba(X_test), bundle["threshold"], bundles[MAIN]["threshold"]
        old = multilabel_report(Y_test, old_scores, old_t)
        better = is_better(metrics[MAIN], old)
        origins = data.origin.to_numpy()[test]
        by_origin = [(o, int((origins == o).sum()),
                      multilabel_report(Y_test[origins == o], old_scores[origins == o], old_t)["micro_f1"],
                      multilabel_report(Y_test[origins == o], scores[MAIN][origins == o], new_t)["micro_f1"])
                     for o in ("origine", "nouvelles") if (origins == o).any()]
        text = report_md(old, metrics[MAIN], metrics, by_origin, len(order), int(test.sum()), better)
        print("\n" + text)
        if args.report:
            args.report.write_text(text, encoding="utf-8")

    if (better or args.force) and not args.dry_run:
        Path("models").mkdir(exist_ok=True); Path("results").mkdir(exist_ok=True)
        for name, (_, filename) in MODELS.items():
            joblib.dump(bundles[name], Path("models") / filename, compress=3)
            (Path("results") / f"{name}_metrics.json").write_text(json.dumps(metrics[name], indent=1), encoding="utf-8")
        print("Modèles et métriques remplacés.")
    output(improved=str(better).lower())
    return better


if __name__ == "__main__":
    main()
