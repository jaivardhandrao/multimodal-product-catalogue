"""Serving layer: a process-wide singleton that loads the persisted catalogue
(numpy index + metadata) once and wires up an OrchestratorAgent for the web API.

Used by the FastAPI app in `api/index.py`. Kept separate from `ingest.py` so the
serving path never triggers an (expensive) re-ingest — it only reads what
`make ingest` already wrote to disk.
"""
from __future__ import annotations

import threading
from functools import lru_cache
from pathlib import Path

from . import config
from .agents.analytics import AnalyticsAgent
from .agents.orchestrator import OrchestratorAgent
from .ingest import load_persisted
from .openai_client import get_client

_lock = threading.Lock()


def _image_filename(image_path: str) -> str:
    """The basename of a product's image, resolvable inside the bundled fixtures."""
    return Path(image_path).name


@lru_cache(maxsize=1)
def _load() -> tuple[OrchestratorAgent, dict]:
    """Build (once) the orchestrator + product map over the persisted catalogue.

    Lazy + cached so a serverless cold start pays the load cost only once and
    warm invocations reuse it. Thread-guarded for safety under concurrent first
    hits.
    """
    with _lock:
        client = get_client()
        index, products = load_persisted()
        analytics = AnalyticsAgent(db_path=config.ANALYTICS_DB, client=client)
        orchestrator = OrchestratorAgent(client, index, products, analytics)
        return orchestrator, products


def get_orchestrator() -> OrchestratorAgent:
    """The live OrchestratorAgent over the persisted catalogue."""
    return _load()[0]


def get_products() -> dict:
    """The id -> Product map backing the live orchestrator."""
    return _load()[1]


def resolve_image_path(product_id: str):
    """Absolute path to a catalogue product's image inside the fixtures bundle.

    Stored `image_path` values are absolute paths from ingest time, so we resolve
    by basename against the shipped fixtures dir — portable across machines and
    the deployed filesystem. Returns None if the product/image is unknown.
    """
    products = get_products()
    product = products.get(product_id)
    if product is None or not product.image_path:
        return None
    candidate = config.CATALOGUE_DIR / _image_filename(product.image_path)
    return candidate if candidate.exists() else None
