"""Tests de l'API avec les vrais modèles exportés (models/). Lancer : python -m pytest"""
import csv
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.preprocessing import MultiLabelBinarizer

from app.api import app
from text_utils import multilabel_report
from train import load_dataset

MODELS = ["tfidf", "tfidf_75", "tfidf_50", "tfidf_25", "distilbert"]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:   # déclenche le chargement des modèles (lifespan)
        yield c


@pytest.fixture(scope="module")
def models(client):
    return client.get("/health").json()["models"]


def test_health_lists_loaded_models(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert {"tfidf", "tfidf_75", "tfidf_50", "tfidf_25"} <= set(r.json()["models"])


def test_root_redirects_to_docs(client):
    r = client.get("/")
    assert r.status_code == 200 and r.url.path == "/docs"


def test_models_describe_tags_and_default(client):
    infos = client.get("/models").json()
    assert sum(m["default"] for m in infos) == 1
    assert all(len(m["tags"]) == 50 and 0 < m["threshold"] < 1 for m in infos)
    # Métriques de test des notebooks (results/<nom>_metrics.json), exposées pour l'interface
    assert all(0 < m["metrics"]["precision@1"] < 1 and "macro_f1" in m["metrics"] for m in infos)


def test_smaller_models_saw_fewer_questions(client):
    n = {m["name"]: m["n_train"] for m in client.get("/models").json()}
    assert n["tfidf_25"] < n["tfidf_50"] < n["tfidf_75"] < n["tfidf"]


def test_predict_threshold_can_be_changed(client):
    title = "How to center a div horizontally?"
    default = client.post("/predict", json={"title": title, "model": "tfidf"}).json()
    infos = {m["name"]: m for m in client.get("/models").json()}
    assert default["threshold"] == infos["tfidf"]["threshold"]
    # Seuil plus bas : au moins autant de tags retenus ; très haut : seul le plus probable reste
    low = client.post("/predict", json={"title": title, "model": "tfidf", "threshold": 0.05}).json()
    high = client.post("/predict", json={"title": title, "model": "tfidf", "threshold": 0.999}).json()
    assert low["threshold"] == 0.05 and set(default["tags"]) <= set(low["tags"])
    assert high["tags"] == [default["top"][0]["tag"]]
    zero = client.post("/predict", json={"title": title, "model": "tfidf", "threshold": 0}).json()
    one = client.post("/predict", json={"title": title, "model": "tfidf", "threshold": 1}).json()
    assert len(zero["tags"]) == 50 and len(one["tags"]) == 1   # bornes 0 et 1 acceptées
    assert client.post("/predict", json={"title": title, "threshold": 1.5}).status_code == 422
    batch = client.post("/predict/batch", files={"file": ("q.txt", title.encode())},
                        data={"model": "tfidf", "threshold": "0.05"}).json()
    assert batch["threshold"] == 0.05 and batch["predictions"][0]["tags"] == low["tags"]


@pytest.mark.parametrize("model", ["tfidf", "distilbert"])
@pytest.mark.parametrize("title, expected", [
    ("Segmentation fault when using malloc in a loop", "c"),
    ("Rails migration fails with undefined method", "ruby-on-rails"),
])
def test_predict_single_question(client, models, model, title, expected):
    if model not in models:
        pytest.skip(f"modèle {model} absent")
    r = client.post("/predict", json={"title": title, "model": model, "top_k": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == model and body["title"] == title
    assert expected in body["tags"]
    assert len(body["top"]) == 5
    scores = [t["score"] for t in body["top"]]
    assert scores == sorted(scores, reverse=True)
    assert body["tags"][0] == body["top"][0]["tag"]   # le plus probable est toujours retenu


def test_predict_uses_default_model(client):
    assert client.post("/predict", json={"title": "How to center a div?"}).json()["model"] == "tfidf"


@pytest.mark.parametrize("payload", [
    {"title": ""}, {"title": "   "}, {"title": "x" * 301}, {"title": "ok", "model": "gpt"}, {"title": "ok", "top_k": 0},
])
def test_predict_rejects_invalid_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_batch_csv_returns_json_aligned_with_rows(client):
    content = "id;title\n1;How to center a div?\n2;\n3;LINQ group by in C#\n"
    r = client.post("/predict/batch", files={"file": ("q.csv", content)}, data={"top_k": "2"})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 3
    assert body["predictions"][1] == {"title": "", "tags": [], "top": []}
    assert "c#" in body["predictions"][2]["tags"]
    assert all(len(p["top"]) == 2 for p in body["predictions"] if p["title"])


def test_batch_csv_output_keeps_input_columns(client):
    content = "id,Title\n7,Segmentation fault when using malloc in a loop\n8,How to center a div?\n"
    r = client.post("/predict/batch", files={"file": ("q.csv", content)}, params={"format": "csv"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    rows = list(csv.DictReader(io.StringIO(r.text)))
    assert [row["id"] for row in rows] == ["7", "8"]
    assert "c" in rows[0]["predicted_tags"].split("|")
    assert rows[0]["top_tags"].count(":") == 3


def test_batch_txt_one_title_per_line(client):
    r = client.post("/predict/batch", files={"file": ("q.txt", "How to center a div?\n\nLINQ group by in C#\n")})
    assert r.status_code == 200 and r.json()["count"] == 2


@pytest.mark.parametrize("name, content, status", [
    ("q.csv", "id,question\n1,hello\n", 422),   # pas de colonne title
    ("q.csv", "title\n", 422),                  # aucun titre
    ("q.txt", "a\n" * 5001, 413),               # trop de lignes
])
def test_batch_rejects_bad_files(client, name, content, status):
    assert client.post("/predict/batch", files={"file": (name, content)}).status_code == status


@pytest.mark.parametrize("model", MODELS)
def test_api_reproduces_test_set_metrics(client, models, model):
    """Sur le jeu de test, l'API doit redonner les métriques calculées à l'entraînement."""
    if model not in models:
        pytest.skip(f"modèle {model} absent")
    with open(f"results/{model}_metrics.json", encoding="utf-8") as f:
        expected = json.load(f)
    # Le jeu de test s'agrandit avec les nouvelles données : on reprend celui qui a servi à noter ce modèle
    data = load_dataset(expected.get("new_files", {}))
    test_set = data[data.test].reset_index(drop=True)
    preds = []
    for i in range(0, len(test_set), 5000):   # limite de l'API par fichier
        content = test_set[["title"]][i:i + 5000].to_csv(index=False)
        r = client.post("/predict/batch", files={"file": ("test.csv", content)}, data={"model": model, "top_k": "1"})
        preds += r.json()["predictions"]

    tags = next(m for m in client.get("/models").json() if m["name"] == model)["tags"]
    y = MultiLabelBinarizer(classes=tags).fit_transform(test_set.target)
    # Scores reconstruits : 1 pour les tags prédits, top-1 en tête -> mêmes décisions et même P@1
    scores = np.zeros_like(y, dtype=float)
    for i, p in enumerate(preds):
        for t in p["tags"]:
            scores[i, tags.index(t)] = 0.5
        scores[i, tags.index(p["top"][0]["tag"])] = 1.0
    rep = multilabel_report(y, scores, 0.5)

    for k in ("precision@1", "micro_f1", "macro_f1"):
        assert rep[k] == pytest.approx(expected[k], abs=1e-6), k
