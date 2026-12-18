"""Tests du réentraînement : lecture des nouvelles données, séparation entraînement / test, règle de remplacement."""
import json
from pathlib import Path

import pytest

import train

WIDE = "question;tag1;tag2;tag3\nHow to sort a list in Python?;Python;list;\nCenter a div;css;;\nNo tag here;;;\n"
LONG = "post_id,tag_name,title\n1,python,How to sort?\n1,list,How to sort?\n2,c,Why segfault?\n"


def test_read_both_formats(tmp_path):
    (tmp_path / "a.csv").write_text(WIDE, encoding="utf-8-sig")
    (tmp_path / "b.csv").write_text(LONG, encoding="utf-8")
    assert train.read_new(tmp_path / "a.csv").tags.tolist() == [["python", "list"], ["css"]]   # sans tag : ignorée
    assert train.read_new(tmp_path / "b.csv").tags.tolist() == [["python", "list"], ["c"]]


def test_unknown_format_is_refused(tmp_path):
    (tmp_path / "a.csv").write_text("id,texte\n1,x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="colonnes attendues"):
        train.read_new(tmp_path / "a.csv")


def test_split_is_stable_and_without_leak(tmp_path):
    rows = [f"Question number {i} about python;python" for i in range(500)]
    (tmp_path / "a.csv").write_text("question;tag1\n" + "\n".join(rows), encoding="utf-8")
    first = train.load_dataset(new_dir=tmp_path)
    old_titles = first[first.origin == "origine"].title
    # Deuxième fichier : une question déjà dans a.csv, une déjà dans les données d'origine, une nouvelle
    (tmp_path / "b.csv").write_text(f'title\ttag1\n{rows[0].split(";")[0].upper()}\tpython\n'
                                    f'{old_titles.iloc[0]}\tpython\nBrand new one\tpython\n', encoding="utf-8")
    second = train.load_dataset(new_dir=tmp_path)
    assert len(second) == len(first) + 1
    assert second.test[:len(first)].tolist() == first.test.tolist()   # le jeu de test ne change pas, il s'agrandit
    assert 60 < first[first.origin == "nouvelles"].test.sum() < 140   # environ une sur cinq


def test_fingerprint_ignores_line_endings(tmp_path):
    (tmp_path / "a.csv").write_bytes(b"question;tag1\nx;c\n")
    unix = train.new_files(tmp_path)
    (tmp_path / "a.csv").write_bytes(b"question;tag1\r\nx;c\r\n")
    assert train.new_files(tmp_path) == unix


@pytest.mark.parametrize("p1, f1, expected", [
    (0.6, 0.6, True), (0.6, 0.5, False), (0.4, 0.6, False), (0.5, 0.5, False),
    (0.505, 0.505, True), (0.504, 0.6, False)])
def test_replaced_only_if_both_metrics_gain_half_a_point(p1, f1, expected):
    assert train.is_better({"precision@1": p1, "micro_f1": f1}, {"precision@1": 0.5, "micro_f1": 0.5}) is expected


def test_nothing_to_do_without_new_data(tmp_path, monkeypatch):
    """Mêmes fichiers qu'au dernier entraînement : pas de réentraînement, et le workflow s'arrête là."""
    trained_on = json.loads(Path("results/tfidf_metrics.json").read_text(encoding="utf-8"))["new_files"]
    monkeypatch.setattr(train, "new_files", lambda *_: trained_on)
    monkeypatch.setattr(train, "fit_all", lambda *_: pytest.fail("réentraînement inutile"))
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "out"))
    assert train.main([]) is False
    assert (tmp_path / "out").read_text() == "improved=false\n"
