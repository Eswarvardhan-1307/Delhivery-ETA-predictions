import sys
from pathlib import Path
from contextlib import asynccontextmanager

# ── Ensure project root is in sys.path ─────────────────────────────────────────
# This ensures imports like `from backend.xxx import yyy` work whether the server
# is launched via `uvicorn backend.main:app`, `python backend/main.py`, or tests.
_BACKEND_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _BACKEND_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.utils.config import settings
from backend.utils.logging_config import logger
from backend.ml.model_loader import ModelRegistry

# API Routers
from backend.api.routes.dashboard import router as dashboard_router
from backend.api.routes.graph import router as graph_router
from backend.api.routes.bottlenecks import router as bottlenecks_router
from backend.api.routes.prediction import router as prediction_router
from backend.api.routes.models import router as models_router
from backend.api.routes.route_analysis import router as route_analysis_router
from backend.api.routes.scenarios import router as scenarios_router
from backend.api.routes.reports import router as reports_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialises services and ML model registry on startup."""
    logger.info("Initializing Logistics ETA Backend service...")
    registry = ModelRegistry.get_instance()
    app.state.model_registry = registry
    status = registry.get_status()
    logger.info(f"Model Registry status: {status}")
    yield
    logger.info("Shutting down Logistics ETA Backend service...")


app = FastAPI(
    title="Logistics Network Intelligence & ETA Prediction API",
    description="Full-stack enterprise API for live delivery ETA estimation using Graph Neural Networks and Machine Learning.",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# CORS configuration for Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include all API modules under /api prefix
api_routers = [
    dashboard_router,
    graph_router,
    bottlenecks_router,
    prediction_router,
    models_router,
    route_analysis_router,
    scenarios_router,
    reports_router
]

for r in api_routers:
    app.include_router(r, prefix="/api")


# ── Health & Diagnostic Endpoints ─────────────────────────────────────────────
@app.get("/", tags=["Health"])
@app.get("/api", tags=["Health"])
def root():
    return {
        "status": "healthy",
        "service": "Logistics Network Intelligence API",
        "version": "2.0.0",
        "docs_url": "/docs"
    }


@app.get("/health", tags=["Health"])
@app.get("/api/health", tags=["Health"])
def health_check():
    registry = ModelRegistry.get_instance()
    return {
        "status": "healthy",
        "models": registry.get_status(),
        "data_source": str(settings.OUTPUTS_DIR),
    }


# ── Exception Handlers ────────────────────────────────────────────────────────
@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": "HTTPException", "detail": exc.detail, "path": request.url.path}
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={"error": "ValidationError", "detail": exc.errors(), "path": request.url.path}
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Global exception on {request.url.path}: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "InternalServerError", "detail": str(exc), "path": request.url.path}
    )


if __name__ == "__main__":
    uvicorn.run(
        "backend.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        app_dir=str(_PROJECT_ROOT)
    )