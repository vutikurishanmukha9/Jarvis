import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.modules.career.scorer.config import FRONTEND_DIR
from src.modules.career.scorer.exceptions import ResumeAnalyzerError
from src.modules.career.scorer.rate_limiter import limiter, rate_limiting_enabled
from src.modules.career.scorer.routes import analyze_router, ats_router, general_router, match_router, upload_router
from src.modules.career.scorer.services.model_manager import load_all_models

# -------------------- LOGGING --------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
    force=True,
)
logger = logging.getLogger(__name__)

logger.info("=" * 60)
logger.info(" AI Resume Analyzer Starting (FastAPI)...")
logger.info("=" * 60)


# -------------------- LIFESPAN (startup/shutdown) --------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan - handles startup and shutdown events"""
    # Startup: load models synchronously so the server is fully ready
    # before accepting traffic.  Container health checks should use
    # /ready (not /health) to gate traffic until this completes.
    logger.info("Loading ML models (server will accept requests after this)...")
    load_all_models()
    logger.info("All models loaded — server ready")

    yield

    # Shutdown
    logger.info("Application shutting down...")


# -------------------- APP CREATION --------------------
app = FastAPI(
    title="AI Resume Analyzer",
    description="Analyze resumes, match against job descriptions, and calculate ATS scores",
    version="2.0.0",
    lifespan=lifespan,
)

# -------------------- MIDDLEWARE --------------------
# CORS for split deployment (React frontend + FastAPI backend)
# Use ALLOWED_ORIGINS env var in production; defaults to dev origins.
_allowed_origins = os.environ.get(
    "ALLOWED_ORIGINS", "http://localhost:5173,http://localhost:3000,http://localhost:8000"
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _allowed_origins],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rate limiting
if rate_limiting_enabled:
    from slowapi import _rate_limit_exceeded_handler
    from slowapi.errors import RateLimitExceeded

    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    logger.info("Rate limiting enabled")


# -------------------- API ROUTES --------------------
app.include_router(general_router)
app.include_router(upload_router)
app.include_router(match_router)
app.include_router(ats_router)
app.include_router(analyze_router)


# -------------------- REACT FRONTEND (Production) --------------------
# Serve the React build in production (after `npm run build`)
react_dist_dir = (FRONTEND_DIR / "dist").resolve()


def _frontend_file(root: Path, requested: str) -> Path:
    try:
        target = (root / requested).resolve()
        if not target.is_relative_to(root):
            raise HTTPException(status_code=404)
        if target.is_file():
            return target
        index = (root / "index.html").resolve()
        if index.is_relative_to(root) and index.is_file():
            return index
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=404) from exc
    raise HTTPException(status_code=404)


if react_dist_dir.is_dir():
    # Serve static assets (JS, CSS, images)
    assets_dir = (react_dist_dir / "assets").resolve()
    if assets_dir.is_relative_to(react_dist_dir) and assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")
    logger.info(f"React production build mounted from: {react_dist_dir}")

    # SPA fallback: serve index.html for all non-API routes
    @app.get("/{full_path:path}")
    async def serve_react_app(full_path: str):
        """Serve the React SPA for any non-API route"""
        return FileResponse(_frontend_file(react_dist_dir, full_path))
else:
    logger.info("No React build found. Run 'cd frontend && npm run build' for production deployment.")
    logger.info("In development, start the React dev server: 'cd frontend && npm run dev'")


# -------------------- ERROR HANDLERS --------------------
@app.exception_handler(ResumeAnalyzerError)
async def handle_resume_analyzer_error(request: Request, error: ResumeAnalyzerError):
    """Handle all custom Resume Analyzer exceptions"""
    logger.warning(f"{error.__class__.__name__}: {error.message}")
    return JSONResponse(status_code=error.status_code, content=error.to_dict())


@app.exception_handler(413)
async def request_entity_too_large(request: Request, exc):
    """Handle file too large error"""
    return JSONResponse(status_code=413, content={"error": "File size exceeds 16MB limit"})


@app.exception_handler(404)
async def not_found(request: Request, exc):
    """Handle 404 errors"""
    return JSONResponse(status_code=404, content={"error": "Endpoint not found"})


@app.exception_handler(500)
async def internal_error(request: Request, exc):
    """Handle 500 errors"""
    logger.error(f"Internal server error: {exc}")
    return JSONResponse(status_code=500, content={"error": "Internal server error"})
