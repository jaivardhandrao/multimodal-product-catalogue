"""FastAPI app exposing the multimodal product catalogue over HTTP.

Local dev:   uvicorn api.index:app --reload --port 8000
On Vercel:   this module's `app` is served as a Python (ASGI) Function; every
             `/api/*` request is rewritten to it (see vercel.json).

Routes (all under /api so they coexist with the static UI in public/):
    GET  /api/health             -> liveness + catalogue size + models in use
    GET  /api/products           -> the full catalogue (cards on first load)
    GET  /api/image/{id}         -> a product's image bytes (from fixtures)
    POST /api/search             -> {text?, image?(base64/dataURL), session_id} -> matches
    POST /api/click              -> {session_id, query_id?} record a click
    GET  /api/analytics          -> AnalyticsReport summary
"""
from __future__ import annotations

import base64
import os
import sys
from pathlib import Path
from typing import Optional

# Make the repo root importable when run as a Vercel function (cwd varies).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from catalogue_intel import config
from catalogue_intel.models import SearchRequest

app = FastAPI(title="Multimodal Product Catalogue", version="1.0.0")


# --------------------------------------------------------------------------- #
# Request bodies                                                              #
# --------------------------------------------------------------------------- #
class SearchBody(BaseModel):
    text: Optional[str] = None
    image: Optional[str] = None  # base64 or a data: URL
    session_id: str = "web"


class ClickBody(BaseModel):
    session_id: str = "web"
    query_id: Optional[str] = None


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #
def _strip_data_url(image: Optional[str]) -> Optional[str]:
    """Accept a raw base64 string or a `data:image/...;base64,XXXX` URL."""
    if not image:
        return None
    if image.startswith("data:") and "," in image:
        return image.split(",", 1)[1]
    return image


def _service():
    # Imported lazily so the module imports cleanly even before a catalogue is
    # built (health check can still report the error).
    from catalogue_intel import service

    return service


# --------------------------------------------------------------------------- #
# Routes                                                                      #
# --------------------------------------------------------------------------- #
@app.get("/api/health")
def health():
    info = {
        "status": "ok",
        "chat_model": config.CHAT_MODEL,
        "embed_model": config.EMBED_MODEL,
        "vector_backend": config.VECTOR_BACKEND,
    }
    try:
        info["catalogue_size"] = len(_service().get_products())
    except Exception as exc:  # catalogue not built / key missing
        info["status"] = "degraded"
        info["error"] = str(exc)
    return info


@app.get("/api/products")
def products():
    prods = _service().get_products()
    return [
        {
            "id": p.id,
            "title": p.title,
            "category": p.category,
            "description": p.description,
            "attributes": p.attributes.model_dump(),
            "image_url": f"/api/image/{p.id}",
        }
        for p in prods.values()
    ]


@app.get("/api/image/{product_id}")
def image(product_id: str):
    path = _service().resolve_image_path(product_id)
    if path is None:
        raise HTTPException(status_code=404, detail="image not found")
    return FileResponse(str(path), media_type="image/jpeg")


@app.post("/api/search")
def search(body: SearchBody):
    if not (body.text and body.text.strip()) and not body.image:
        raise HTTPException(status_code=400, detail="provide text, image, or both")

    req = SearchRequest(
        text=body.text,
        image=_strip_data_url(body.image),
        session_id=body.session_id,
    )
    try:
        resp = _service().get_orchestrator().run(req, top_k=6)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"search failed: {exc}") from exc

    last = _service().get_orchestrator()._sessions.get(body.session_id, {})
    return {
        "intent": resp.intent.value,
        "dispatched_agent": resp.dispatched_agent,
        "query_text": resp.query_text,
        "latency_ms": round(resp.latency_ms, 1),
        "query_id": last.get("last_qid"),
        "matches": [
            {
                "id": m.id,
                "title": m.title,
                "category": m.category,
                "score": round(m.score, 4),
                "description": m.description,
                "attributes": m.attributes.model_dump(),
                "image_url": f"/api/image/{m.id}",
            }
            for m in resp.matches
        ],
    }


@app.post("/api/click")
def click(body: ClickBody):
    _service().get_orchestrator().register_click(body.session_id, body.query_id)
    return {"ok": True}


@app.get("/api/analytics")
def analytics():
    report = _service().get_orchestrator().analytics.report()
    return report.model_dump()
