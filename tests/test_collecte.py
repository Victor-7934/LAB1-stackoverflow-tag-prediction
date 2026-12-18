"""Tests de la collecte, avec une fausse API Stack Exchange (aucun appel réseau)."""
import httpx
import pytest

import collecte
import train


def question(i, **kw):
    return {"question_id": i, "creation_date": 1000 + i, "title": f"Question {i}", "tags": ["python"],
            "link": f"https://stackoverflow.com/q/{i}", **kw}


def fake_api(monkeypatch, questions, calls, size=2):
    def handler(request):
        p = request.url.params
        calls.append(p)
        found = [q for q in questions if int(p["fromdate"]) <= q["creation_date"] <= int(p["todate"])]
        start = (int(p["page"]) - 1) * size
        return httpx.Response(200, json={"items": found[start:start + size], "quota_remaining": 9,
                                         "has_more": start + size < len(found)})
    real = httpx.Client
    monkeypatch.setattr(collecte.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(collecte.time, "sleep", lambda s: None)


def test_collect_writes_file_usable_by_train(tmp_path, monkeypatch):
    calls = []
    fake_api(monkeypatch, [question(1, title="What&#39;s &quot;x&quot;?", tags=["c", "c++"]), question(2)], calls)
    monkeypatch.setattr(collecte.time, "time", lambda: 5000)
    path = collecte.main(["--out-dir", str(tmp_path)])
    df = train.read_new(path)
    assert df.title.tolist() == ["What's \"x\"?", "Question 2"] and df.tags.tolist() == [["c", "c++"], ["python"]]
    # Deuxième collecte : repart juste après la dernière question, donc rien de nouveau
    assert collecte.main(["--out-dir", str(tmp_path)]) is None
    assert calls[-1]["fromdate"] == "1003"


def test_goes_past_the_25_page_limit_without_duplicates(monkeypatch):
    calls = []
    fake_api(monkeypatch, [question(i) for i in range(120)], calls)
    with collecte.httpx.Client() as http:
        df = collecte.to_frame(collecte.fetch(http, 0, 9999, 1000))
    assert df.question_id.tolist() == list(range(120))
    assert max(int(c["page"]) for c in calls) == 25


def test_api_refusal_is_explained():
    def handler(request):
        return httpx.Response(400, json={"error_message": "too many requests from this IP"})
    with httpx.Client(transport=httpx.MockTransport(handler)) as http, pytest.raises(SystemExit, match="too many"):
        collecte.fetch(http, 0, 9999, 10)
