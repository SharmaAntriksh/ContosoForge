"""
web/api.py - FastAPI backend for ContosoForge.

Exposes the pipeline via REST + SSE,
consumed by the React SPA served from web/frontend/.

Launch:  python -m uvicorn web.api:app --port 8502
   or:   .\\scripts\\run_web.ps1
"""

from __future__ import annotations

import asyncio
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from src import __version__
from src.exceptions import ConfigError
from web.routes.config_routes import router as config_router
from web.routes.models_routes import router as models_router
from web.routes.generation_routes import (
    router as generation_router,
    shutdown_generation,
)
from web.routes.presets_routes import router as presets_router
from web.routes.data_routes import router as data_router
from web.routes.import_routes import router as import_router, shutdown_import

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

@asynccontextmanager
async def _lifespan(app: FastAPI):
    yield
    # Stop both kinds of child process together, each with its grace window.
    await asyncio.gather(
        asyncio.to_thread(shutdown_generation),
        asyncio.to_thread(shutdown_import),
    )


app = FastAPI(
    title="ContosoForge",
    version=__version__,
    lifespan=_lifespan,
)


@app.exception_handler(ConfigError)
def _config_error(request: Request, exc: ConfigError) -> JSONResponse:
    """An invalid config file is the user's to fix: show the message, not a 500."""
    return JSONResponse({"detail": str(exc)}, status_code=400)


_DEFAULT_CORS_ORIGINS = [
    "http://localhost:8502",
    "http://127.0.0.1:8502",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
_cors_env = os.environ.get("CORS_ORIGINS", "")
_cors_origins = [o.strip() for o in _cors_env.split(",") if o.strip()] if _cors_env else _DEFAULT_CORS_ORIGINS

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Content-Type", "Authorization"],
)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self'; "
            "style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; "
            "font-src 'self'; "
            "connect-src 'self'; "
            "object-src 'none'; "
            "base-uri 'self'; "
            "form-action 'self'; "
            "frame-ancestors 'none'"
        )
        return response


app.add_middleware(SecurityHeadersMiddleware)


def _host_name(netloc: str) -> str | None:
    """Lower-case host name of a Host header or URL authority, without port."""
    try:
        return urlsplit("//" + netloc.strip()).hostname
    except ValueError:
        return None


def _allowed_hosts() -> set[str]:
    """Host names the server answers to: this computer, the CORS origins, and
    WEB_ALLOWED_HOSTS for someone who serves the UI on purpose under another name."""
    names = {"localhost", "127.0.0.1", "::1"}
    names.update(urlsplit(origin).hostname or "" for origin in _cors_origins)
    extra = os.environ.get("WEB_ALLOWED_HOSTS", "")
    names.update(name.strip().lower() for name in extra.split(",") if name.strip())
    names.discard("")
    return names


_ALLOWED_HOSTS = _allowed_hosts()
_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


class LocalRequestMiddleware(BaseHTTPMiddleware):
    """Answer only requests meant for this computer, and changes only from its own pages.

    The Host check stops DNS rebinding: a website whose name points at
    127.0.0.1 still sends its own name. The Origin check stops other websites
    from changing state with simple requests (a POST without a body needs no
    CORS preflight). Browsers send Origin with every POST; scripts and the
    command line send none and are not affected.
    """

    async def dispatch(self, request: Request, call_next):
        host = request.headers.get("host", "")
        if _host_name(host) not in _ALLOWED_HOSTS:
            return JSONResponse(
                {"detail": "This server only answers requests for localhost. "
                           "Set WEB_ALLOWED_HOSTS to serve it under another name."},
                status_code=400,
            )
        if request.method not in _SAFE_METHODS:
            origin = request.headers.get("origin")
            if origin is not None and origin not in _cors_origins:
                parts = urlsplit(origin)
                if parts.scheme not in ("http", "https") or parts.netloc.lower() != host.lower():
                    return JSONResponse(
                        {"detail": "Requests from other websites are not accepted."},
                        status_code=403,
                    )
        return await call_next(request)


# Added last, so it runs first.
app.add_middleware(LocalRequestMiddleware)

# ---------------------------------------------------------------------------
# Include routers — backward-compatible paths (no prefix)
# ---------------------------------------------------------------------------

app.include_router(config_router)
app.include_router(models_router)
app.include_router(generation_router)
app.include_router(presets_router)
app.include_router(data_router)
app.include_router(import_router)

# ---------------------------------------------------------------------------
# Include routers — versioned paths (/v1/api/...)
# ---------------------------------------------------------------------------

app.include_router(config_router, prefix="/v1")
app.include_router(models_router, prefix="/v1")
app.include_router(generation_router, prefix="/v1")
app.include_router(presets_router, prefix="/v1")
app.include_router(data_router, prefix="/v1")
app.include_router(import_router, prefix="/v1")

# ---------------------------------------------------------------------------
# Favicon (suppress browser 404)
# ---------------------------------------------------------------------------

_FAVICON_SVG = (
    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    b'<rect width="32" height="32" rx="6" fill="#4f5bd5"/>'
    b'<text x="16" y="23" font-size="20" text-anchor="middle" fill="#fff" '
    b'font-family="system-ui">D</text></svg>'
)


@app.get("/favicon.ico")
def favicon():
    return Response(content=_FAVICON_SVG, media_type="image/svg+xml")


# ---------------------------------------------------------------------------
# Serve frontend
# ---------------------------------------------------------------------------

_FRONTEND_SOURCE_DIR = Path(__file__).resolve().parent / "frontend"
_FRONTEND_DIR = _FRONTEND_SOURCE_DIR / "dist"
_HASHED_ASSET_RE = re.compile(r"(?:^|/)[^/]+-[a-z0-9]{8,}\.(?:css|js)$", re.I)


class ProductionStaticFiles(StaticFiles):
    """Serve fingerprinted assets with long-lived immutable caching."""

    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        if response.status_code == 200:
            if _HASHED_ASSET_RE.search(path):
                response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
            else:
                response.headers["Cache-Control"] = "no-cache"
        return response


@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    index = _FRONTEND_DIR / "index.html"
    if not index.exists():
        raise HTTPException(
            404,
            "Frontend build not found. Restore committed web/frontend/dist assets "
            "or run 'npm ci && npm run build' in web/frontend.",
        )
    return HTMLResponse(
        content=index.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-cache"},
    )


if _FRONTEND_DIR.is_dir():
    app.mount(
        "/static",
        ProductionStaticFiles(directory=str(_FRONTEND_DIR)),
        name="static",
    )
