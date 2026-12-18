"""Where the experiments' data live: code in `experiments/scripts/`, data
(caches, stream outputs, runs) under `DATA`, never next to the code.
`EXPERIMENTS_DATA` overrides the default `experiments/data/`."""
from __future__ import annotations

import os
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent.parent
DATA = Path(os.environ.get("EXPERIMENTS_DATA", REPO / "experiments" / "data"))
GENCACHE = DATA / "gencache.sqlite"  # the LLM generation cache (sparql_common.gencache)
