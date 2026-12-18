"""Client HTTP de l'API, utilisé par l'interface Streamlit.

Prend un `httpx.Client` déjà configuré : en test on lui passe le `TestClient` de FastAPI
(qui en hérite), en production un client pointant vers l'URL de l'API.
"""
from __future__ import annotations

import os

import httpx

DEFAULT_API_URL = "http://127.0.0.1:8000"   # surchargé par la variable d'environnement API_URL


class ApiError(Exception):
    """Message lisible par l'utilisateur : API injoignable ou requête refusée."""


class ApiClient:
    def __init__(self, http: httpx.Client | None = None, base_url: str | None = None):
        self.base_url = base_url or os.environ.get("API_URL", DEFAULT_API_URL)
        self._http = http or httpx.Client(base_url=self.base_url, timeout=120)

    def _call(self, method: str, path: str, **kwargs) -> httpx.Response:
        try:
            r = self._http.request(method, path, **kwargs)
        except httpx.TransportError as e:
            raise ApiError(f"API injoignable à {self.base_url} ({type(e).__name__}). "
                           "Est-elle lancée ? uvicorn app.api:app") from e
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            if isinstance(detail, list):   # erreurs de validation FastAPI
                detail = " ; ".join(d.get("msg", str(d)) for d in detail)
            raise ApiError(f"Requête refusée ({r.status_code}) : {detail}")
        return r

    def health(self) -> dict:
        return self._call("GET", "/health").json()

    def models(self) -> list[dict]:
        return self._call("GET", "/models").json()

    def predict(self, title: str, model: str, top_k: int, threshold: float | None = None) -> dict:
        """`threshold` : seuil de décision ; None = celui du modèle."""
        body = {"title": title, "model": model, "top_k": top_k}
        if threshold is not None:
            body["threshold"] = threshold
        return self._call("POST", "/predict", json=body).json()

    def predict_batch_csv(self, filename: str, content: bytes, model: str, top_k: int,
                          threshold: float | None = None) -> bytes:
        """Renvoie le fichier CSV de l'API : colonnes d'origine + predicted_tags + top_tags."""
        data = {"model": model, "top_k": str(top_k)}
        if threshold is not None:
            data["threshold"] = str(threshold)
        return self._call("POST", "/predict/batch", params={"format": "csv"},
                          files={"file": (filename, content)}, data=data).content
