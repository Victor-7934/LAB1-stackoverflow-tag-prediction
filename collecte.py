"""Récupère de vraies questions Stack Overflow et leurs tags par l'API officielle (Stack Exchange).

Lancer :  python collecte.py                 questions posées depuis la dernière collecte (30 jours la première fois)
          python collecte.py --jours 90      questions des 90 derniers jours
          python collecte.py --max 500       s'arrêter à 500 questions

Écrit un nouveau CSV dans data/nouvelles/, que train.py ajoute à l'entraînement.
L'API accepte 300 requêtes de 100 questions par jour et par adresse IP sans clé ; une clé gratuite
(https://stackapps.com/apps/oauth/register), donnée par la variable STACK_API_KEY, porte la limite à 10 000.
Contenu de Stack Overflow sous licence CC BY-SA : la colonne « link » garde la source de chaque question.
"""
from __future__ import annotations

import argparse
import html
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pandas as pd

API = "https://api.stackexchange.com/2.3/questions"
OUT_DIR = Path("data/nouvelles")
PREFIX = "stackoverflow_api_"
DAY = 86400


def last_collected(out_dir: Path = OUT_DIR) -> int | None:
    """Date (timestamp) de la question la plus récente déjà collectée."""
    dates = [int(pd.read_csv(p, usecols=["created"]).created.max()) for p in out_dir.glob(f"{PREFIX}*.csv")]
    return max(dates, default=None)


def fetch(http: httpx.Client, since: int, until: int, max_questions: int) -> list[dict]:
    """Questions créées entre deux dates, de la plus ancienne à la plus récente."""
    # Ordre chronologique : si la limite coupe la collecte, la suivante reprend là où elle s'est arrêtée
    params = {"site": "stackoverflow", "sort": "creation", "order": "asc", "pagesize": 100,
              "fromdate": since, "todate": until}
    if os.environ.get("STACK_API_KEY"):
        params["key"] = os.environ["STACK_API_KEY"]
    items, page = [], 1
    while len(items) < max_questions:
        r = http.get(API, params={**params, "page": page})
        body = r.json() if "json" in r.headers.get("content-type", "") else {}
        if r.status_code != 200:
            # Le message vient de l'API ; l'adresse n'est pas affichée, elle peut contenir la clé
            raise SystemExit(f"L'API Stack Exchange a refusé la requête ({r.status_code}) : "
                             f"{body.get('error_message', 'pas de détail')}")
        items += body["items"]
        # Sans clé, l'API refuse d'aller au-delà de la page 25 : on repart de la dernière date obtenue
        if not body["has_more"]:
            break
        if page == 25:
            params["fromdate"], page = items[-1]["creation_date"], 0
        page += 1
        time.sleep(max(body.get("backoff", 0), 0.1))   # « backoff » : attente imposée par l'API
    print(f"{len(items)} questions reçues, {body['quota_remaining']} requêtes encore possibles aujourd'hui")
    return items[:max_questions]


def to_frame(items: list[dict]) -> pd.DataFrame:
    rows = {q["question_id"]: {"question_id": q["question_id"], "created": q["creation_date"],
                               "question": html.unescape(q["title"]).strip(),   # l'API renvoie &quot; &#39; ...
                               **{f"tag{i + 1}": t for i, t in enumerate(q["tags"][:5])}, "link": q["link"]}
            for q in items}
    columns = ["question_id", "created", "question", *[f"tag{i}" for i in range(1, 6)], "link"]
    return pd.DataFrame(rows.values(), columns=columns)


def main(argv=None) -> Path | None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jours", type=int, help="remonter à ce nombre de jours (défaut : depuis la dernière collecte)")
    ap.add_argument("--max", type=int, default=10_000, help="nombre maximum de questions")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)

    now, last = int(time.time()), last_collected(args.out_dir)
    if args.jours or last is None:
        since = now - (args.jours or 30) * DAY
    else:
        since = last + 1
    with httpx.Client(timeout=30) as http:
        df = to_frame(fetch(http, since, now, args.max))
    if df.empty:
        print("Aucune nouvelle question.")
        return None
    end = datetime.fromtimestamp(int(df.created.max()), timezone.utc)
    path = args.out_dir / f"{PREFIX}{end:%Y-%m-%d_%Hh%M}.csv"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n", encoding="utf-8")
    print(f"{len(df)} questions écrites dans {path}")
    return path


if __name__ == "__main__":
    main()
