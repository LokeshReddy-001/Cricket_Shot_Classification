import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes import analyze, health, jobs
from app.core.config import Settings
from app.ml.model_loader import load_models
from app.services.job_service import JobService


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
        models = load_models(settings)
        service = JobService(settings, models)
        app.state.service = service
        if not models.ensemble_ready:
            raise RuntimeError("All four classifiers and the striker+bat detector are required. Check checkpoint paths and run git lfs pull.")
        logging.getLogger(__name__).info("Loaded four Crease models on %s", models.device)
        try:
            yield
        finally:
            service.pool.shutdown(wait=True)

    app = FastAPI(title="Crease — Cricket Shot Classifier", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins,
                       allow_methods=["GET", "POST", "HEAD"], allow_headers=["*"])
    for route in (analyze.router, jobs.router, health.router):
        app.include_router(route, prefix="/api")
    app.mount("/api/clips", StaticFiles(directory=settings.storage / "clips", check_dir=False), name="clips")
    return app


app = create_app()
