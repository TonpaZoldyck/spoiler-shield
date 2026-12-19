"""Film titles for IMDb ids, looked up on Wikidata.

The IMDb Spoiler Dataset identifies films only by IMDb id. The model needs the
title as context, so ``fetch_imdb_titles`` resolves ids through Wikidata's
"title" property (P1476), preferring English. Results are written to
``imdb_titles.json`` in this package and committed, so the pipeline never
depends on Wikidata being up.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable
from pathlib import Path

TITLES_FILE = Path(__file__).with_name("imdb_titles.json")
WIKIDATA_SPARQL = "https://query.wikidata.org/sparql"
USER_AGENT = "spoiler-shield/0.1 (https://github.com/TonpaZoldyck/spoiler-shield)"
_BATCH = 150

# Films whose only Wikidata title is in the original script. The model reads
# English comments, so it needs the English release title. Hand-checked.
ENGLISH_TITLE_OVERRIDES: dict[str, str] = {
    "tt0042876": "Rashomon",
    "tt0044741": "Ikiru",
    "tt0046438": "Tokyo Story",
    "tt0047478": "Seven Samurai",
    "tt0055630": "Yojimbo",
    "tt0060107": "Andrei Rublev",
    "tt0079944": "Stalker",
    "tt0087544": "Nausicaä of the Valley of the Wind",
    "tt0089881": "Ran",
    "tt0091251": "Come and See",
    "tt0092067": "Castle in the Sky",
    "tt0095327": "Grave of the Fireflies",
    "tt0096283": "My Neighbor Totoro",
    "tt0113568": "Ghost in the Shell",
    "tt0118694": "In the Mood for Love",
    "tt0119698": "Princess Mononoke",
    "tt0245429": "Spirited Away",
    "tt0266308": "Battle Royale",
    "tt0347149": "Howl's Moving Castle",
    "tt0353969": "Memories of Murder",
    "tt0364569": "Oldboy",
    "tt0374887": "Munna Bhai M.B.B.S.",
    "tt0424205": "Joyeux Noël",
    "tt1187043": "3 Idiots",
    "tt1273235": "A Serbian Film",
    "tt1280558": "A Wednesday",
    "tt1379182": "Dogtooth",
    "tt1706620": "Snowpiercer",
    "tt1954470": "Gangs of Wasseypur - Part 1",
    "tt2338151": "PK",
    "tt4016934": "The Handmaiden",
    "tt5074352": "Dangal",
    "tt5311514": "Your Name.",
    "tt5867800": "Aruvi",
}


def _query(ids: list[str]) -> list[dict[str, dict[str, str]]]:
    values = " ".join(f'"{i}"' for i in ids)
    sparql = (
        "SELECT ?imdb ?title WHERE { "
        f"VALUES ?imdb {{ {values} }} ?item wdt:P345 ?imdb . ?item wdt:P1476 ?title }}"
    )
    # POST keeps long VALUES lists out of the URL, which the gateway rejects.
    body = urllib.parse.urlencode({"query": sparql}).encode()
    req = urllib.request.Request(
        WIKIDATA_SPARQL,
        data=body,
        headers={
            "Accept": "application/sparql-results+json",
            "Content-Type": "application/x-www-form-urlencoded",
            "User-Agent": USER_AGENT,
        },
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                return json.load(resp)["results"]["bindings"]
        except urllib.error.HTTPError as err:
            if err.code < 500 or attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))
    raise AssertionError("unreachable")


def pick_title(candidates: list[tuple[str, str]]) -> str:
    """Choose one title from (language, text) pairs: English first, else the first."""
    for lang, text in candidates:
        if lang.startswith("en"):
            return text
    return candidates[0][1]


def normalise_imdb_id(raw: str) -> str:
    """The dataset has a few ids with a trailing slash, such as ``tt0104014/``."""
    return raw.strip().rstrip("/")


def fetch_imdb_titles(ids: Iterable[str], *, pause_s: float = 1.0) -> dict[str, str]:
    """Resolve IMDb ids (``tt...``) to titles. Ids Wikidata doesn't know are omitted."""
    wanted = sorted({normalise_imdb_id(i) for i in ids})
    found: dict[str, list[tuple[str, str]]] = {}
    for start in range(0, len(wanted), _BATCH):
        for row in _query(wanted[start : start + _BATCH]):
            lang = row["title"].get("xml:lang", "")
            found.setdefault(row["imdb"]["value"], []).append((lang, row["title"]["value"]))
        time.sleep(pause_s)  # be polite to the public endpoint
    titles = {imdb_id: pick_title(c) for imdb_id, c in sorted(found.items())}
    titles.update({k: v for k, v in ENGLISH_TITLE_OVERRIDES.items() if k in titles})
    return titles


def load_imdb_titles(path: Path = TITLES_FILE) -> dict[str, str]:
    return json.loads(path.read_text()) if path.exists() else {}


def save_imdb_titles(titles: dict[str, str], path: Path = TITLES_FILE) -> None:
    path.write_text(json.dumps(dict(sorted(titles.items())), indent=0, ensure_ascii=False) + "\n")
