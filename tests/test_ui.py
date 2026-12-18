"""Tests de l'interface Streamlit, branchée sur une vraie API lancée dans un sous-processus."""
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
import streamlit as st
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app.api import app
from app.client import ApiClient, ApiError

APP_PATH = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def api_url():
    port = _free_port()
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.api:app", "--port", str(port)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            try:
                if httpx.get(url + "/health").status_code == 200:
                    break
            except httpx.TransportError:
                time.sleep(0.5)
        else:
            pytest.fail("l'API n'a pas démarré")
        yield url
    finally:
        proc.terminate(); proc.wait(10)


@pytest.fixture(autouse=True)
def clear_streamlit_caches():
    # AppTest exécute le script dans ce processus : le client mis en cache survivrait d'un test à l'autre
    st.cache_resource.clear(); st.cache_data.clear()


@pytest.fixture
def ui(api_url, monkeypatch):
    monkeypatch.setenv("API_URL", api_url)
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def test_page_loads_with_models(ui):
    assert ui.title[0].value.startswith("🏷️")
    assert "Comparer" in ui.sidebar.radio[0].options


def test_sidebar_shows_test_metrics(ui):
    # Un modèle : 4 cartes de métriques ; les deux : un tableau comparatif à la place
    assert {m.label for m in ui.sidebar.metric} == {"Précision@1", "Micro-F1", "Macro-F1", "F1 / question"}
    ui.sidebar.radio[0].set_value("compare").run()
    assert not ui.exception and not ui.sidebar.metric and len(ui.sidebar.dataframe) == 1


def test_predict_one_question(ui):
    ui.text_input[0].input("Segmentation fault when using malloc in a loop")
    ui.button[0].click().run()
    assert not ui.exception
    assert any("`c`" in m.value for m in ui.markdown)


def test_compare_models(ui):
    ui.sidebar.radio[0].set_value("compare").run()
    assert ui.sidebar.multiselect[0].value == ["tfidf", "tfidf_25"]   # le plus et le moins entraîné
    ui.sidebar.multiselect[0].set_value(["tfidf", "tfidf_50", "tfidf_25"])
    ui.selectbox[0].set_value("Rails migration fails with undefined method")
    ui.button[0].click().run()
    assert not ui.exception
    headers = [m.value for m in ui.markdown if m.value.startswith("####")]
    assert headers == ["#### TF-IDF complet", "#### TF-IDF 50 %", "#### TF-IDF 25 %"]


def test_custom_threshold_is_sent_to_api(ui, api_url):
    default = next(m for m in httpx.get(api_url + "/models").json() if m["name"] == "tfidf")["threshold"]
    cutoff = ui.sidebar.slider(key="seuil_tfidf")   # toujours visible, de 0 à 1
    assert (cutoff.min, cutoff.max, cutoff.value) == (0.0, 1.0, round(default, 2))
    cutoff.set_value(0.05).run()
    ui.selectbox[0].set_value("How do I parse JSON in Python?")
    ui.button[0].click().run()
    assert not ui.exception
    assert any("Seuil modifié : 0.05" in c.value for c in ui.caption)


def test_empty_question_shows_warning(ui):
    ui.button[0].click().run()
    assert ui.warning and not ui.exception


def test_api_down_shows_error(monkeypatch):
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")   # port fermé
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert at.error and "injoignable" in at.error[0].value


def test_client_batch_csv_and_errors():
    with TestClient(app) as http:
        client = ApiClient(http=http, base_url="test")
        out = client.predict_batch_csv("q.csv", b"id,title\n1,How to center a div?\n", "tfidf", 3).decode()
        assert out.splitlines()[0] == "id,title,predicted_tags,top_tags"
        with pytest.raises(ApiError, match="title"):
            client.predict_batch_csv("q.csv", b"id,question\n1,x\n", "tfidf", 3)
