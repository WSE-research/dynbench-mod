"""Per-graph blacklists of entities a generated query must not name:
`data/<graph>/entity-blacklist.txt`, one full IRI per line; a line starting
with `#` is a comment."""
from __future__ import annotations

from functools import cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@cache
def entity_blacklist(graph: str) -> frozenset[str]:
    """The blacklisted IRIs of `graph` ("dbpedia", "wikidata"); empty when
    the graph has no blacklist file."""

    path = DATA_DIR / graph / "entity-blacklist.txt"
    if not path.exists():
        return frozenset()
    lines = (line.strip() for line in path.read_text().splitlines())
    return frozenset(line for line in lines if line and not line.startswith("#"))
