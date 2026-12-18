"""API de prédiction des tags Stack Overflow.

Lancer :  uvicorn app.api:app --reload        (depuis la racine du projet)
Doc interactive : http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import io
import json
import os
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from app.predictor import Prediction, load_predictors

MODELS_DIR = os.environ.get("MODELS_DIR", "models")
RESULTS_DIR = os.environ.get("RESULTS_DIR", "results")   # métriques de test (train.py, notebooks)
METRIC_KEYS = ["precision@1", "micro_f1", "macro_f1", "samples_f1", "micro_precision", "micro_recall"]
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "tfidf")   # modèle retenu (cf. README)
MAX_BATCH_ROWS = int(os.environ.get("MAX_BATCH_ROWS", "5000"))
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_TITLE_CHARS = 300


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Les modèles sont chargés une seule fois au démarrage, pas à chaque requête
    app.state.predictors = load_predictors(MODELS_DIR)
    app.state.metrics = {name: _load_metrics(name) for name in app.state.predictors}
    yield


def _load_metrics(name: str) -> dict | None:
    """Contenu de results/<nom>_metrics.json (métriques de test, tailles des jeux), None si absent."""
    path = Path(RESULTS_DIR) / f"{name}_metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _info(name: str, p, raw: dict | None) -> ModelInfo:
    raw = raw or {}
    return ModelInfo(name=name, description=p.description, threshold=p.threshold, tags=p.tags,
                     default=name == DEFAULT_MODEL, n_train=raw.get("n_train"), n_test=raw.get("n_test"),
                     metrics={k: float(raw[k]) for k in METRIC_KEYS if k in raw} or None)


app = FastAPI(
    title="Stack Overflow tag predictor",
    description="Prédit les tags d'une question Stack Overflow (parmi les 50 plus fréquents) à partir de son titre.",
    version="1.0.0",
    lifespan=lifespan,
)


class ModelName(str, Enum):
    tfidf = "tfidf"          # toutes les questions d'entraînement
    tfidf_75 = "tfidf_75"    # 75 % des questions, etc.
    tfidf_50 = "tfidf_50"
    tfidf_25 = "tfidf_25"
    distilbert = "distilbert"


class TagScoreOut(BaseModel):
    tag: str
    score: float = Field(description="Probabilité estimée par le modèle (0 à 1)")


class PredictionOut(BaseModel):
    title: str
    tags: list[str] = Field(description="Tags prédits : score ≥ seuil du modèle, au moins un")
    top: list[TagScoreOut] = Field(description="Les top_k tags les plus probables")


class PredictIn(BaseModel):
    title: str = Field(min_length=1, max_length=MAX_TITLE_CHARS,
                       examples=["Segmentation fault when using malloc in a loop"])
    model: ModelName = ModelName(DEFAULT_MODEL)
    top_k: int = Field(3, ge=1, le=10)
    threshold: float | None = Field(None, ge=0, le=1, description="Seuil de décision ; par défaut celui du modèle")

    @field_validator("title")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("le titre est vide")
        return v.strip()


class PredictOut(PredictionOut):
    model: ModelName
    threshold: float = Field(description="Seuil de décision utilisé")


class BatchOut(BaseModel):
    model: ModelName
    threshold: float = Field(description="Seuil de décision utilisé")
    count: int
    predictions: list[PredictionOut]


class ModelInfo(BaseModel):
    name: ModelName
    description: str
    threshold: float
    tags: list[str]
    default: bool
    metrics: dict[str, float] | None = Field(None, description="Métriques sur le jeu de test")
    n_train: int | None = Field(None, description="Nombre de questions d'entraînement")
    n_test: int | None = Field(None, description="Nombre de questions du jeu de test")


def _predictor(request: Request, model: ModelName):
    predictors = request.app.state.predictors
    if model.value not in predictors:
        raise HTTPException(503, f"Le modèle '{model.value}' n'est pas chargé sur ce serveur "
                                 f"(disponibles : {', '.join(predictors)})")
    return predictors[model.value]


def _out(p: Prediction) -> PredictionOut:
    return PredictionOut(title=p.title, tags=p.tags, top=[TagScoreOut(tag=t.tag, score=t.score) for t in p.top])


@app.get("/", include_in_schema=False)
def root():
    """Ouvrir l'adresse de l'API dans un navigateur mène à la documentation."""
    return RedirectResponse("/docs")


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "models": list(request.app.state.predictors)}


@app.get("/models", response_model=list[ModelInfo])
def models(request: Request):
    return [_info(name, p, request.app.state.metrics.get(name))
            for name, p in request.app.state.predictors.items()]


@app.post("/predict", response_model=PredictOut)
def predict(body: PredictIn, request: Request):
    """Prédit les tags d'une seule question."""
    predictor = _predictor(request, body.model)
    threshold = predictor.threshold if body.threshold is None else body.threshold
    p = predictor.predict([body.title], top_k=body.top_k, threshold=threshold)[0]
    return PredictOut(model=body.model, threshold=threshold, **_out(p).model_dump())


def _read_titles(file: UploadFile, raw: bytes) -> pd.DataFrame:
    """CSV avec une colonne `title` (les autres colonnes sont conservées), ou .txt avec un titre par ligne."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    name = (file.filename or "").lower()
    if name.endswith(".txt"):
        lines = [line.strip() for line in text.splitlines()]
        return pd.DataFrame({"title": [line for line in lines if line]})
    # Séparateur déduit de l'en-tête seul : les titres contiennent souvent des virgules
    header = text.split("\n", 1)[0]
    sep = max([",", ";", "\t"], key=header.count) if any(s in header for s in ",;\t") else ","
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False)
    except Exception as e:
        raise HTTPException(422, f"Fichier CSV illisible : {e}")
    cols = {c.strip().lower(): c for c in df.columns}
    if "title" not in cols:
        raise HTTPException(422, f"Le CSV doit contenir une colonne 'title' (colonnes trouvées : {list(df.columns)})")
    return df.rename(columns={cols["title"]: "title"})


@app.post("/predict/batch", response_model=BatchOut,
          responses={200: {"content": {"text/csv": {}}, "description": "JSON, ou CSV si format=csv"}})
async def predict_batch(
    request: Request,
    file: UploadFile = File(description="CSV avec une colonne 'title', ou .txt avec un titre par ligne"),
    model: ModelName = Form(ModelName(DEFAULT_MODEL)),
    top_k: int = Form(3, ge=1, le=10),
    threshold: float | None = Form(None, ge=0, le=1, description="Seuil de décision ; par défaut celui du modèle"),
    format: str = Query("json", pattern="^(json|csv)$", description="json, ou csv pour récupérer un fichier"),
):
    """Prédit les tags de toutes les questions d'un fichier."""
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Fichier trop gros (max {MAX_UPLOAD_BYTES // 1024 // 1024} Mo)")
    df = _read_titles(file, raw)
    if df.empty:
        raise HTTPException(422, "Le fichier ne contient aucun titre")
    if len(df) > MAX_BATCH_ROWS:
        raise HTTPException(413, f"Trop de lignes : {len(df)} (max {MAX_BATCH_ROWS})")

    titles = df["title"].astype(str).str.strip().str.slice(0, MAX_TITLE_CHARS)
    filled = titles != ""
    predictor = _predictor(request, model)
    threshold = predictor.threshold if threshold is None else threshold
    preds = dict(zip(titles.index[filled],
                     predictor.predict(titles[filled].tolist(), top_k=top_k, threshold=threshold)))
    # Une ligne sans titre reste dans la sortie (pour garder l'alignement avec le fichier), sans tags
    outs = [_out(preds[i]) if i in preds else PredictionOut(title="", tags=[], top=[]) for i in titles.index]

    if format == "csv":
        res = df.copy()
        res["predicted_tags"] = ["|".join(o.tags) for o in outs]
        res["top_tags"] = ["|".join(f"{t.tag}:{t.score:.2f}" for t in o.top) for o in outs]
        buf = io.StringIO()
        res.to_csv(buf, index=False, lineterminator="\n")
        return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                                 headers={"Content-Disposition": "attachment; filename=predictions.csv"})
    return BatchOut(model=model, threshold=threshold, count=len(outs), predictions=outs)
