from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import collections, documents, health, ingest, search, workflows
from app.config import settings
from app.deps import get_store, get_workflow_store


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_store()
    get_workflow_store()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="VectorVault API",
        version="0.1.0",
        description="Document parser, chunking preview, and ChromaDB vector store API.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router, prefix="/api")
    app.include_router(collections.router, prefix="/api")
    app.include_router(ingest.router, prefix="/api")
    app.include_router(documents.router, prefix="/api")
    app.include_router(search.router, prefix="/api")
    app.include_router(workflows.router, prefix="/api")

    return app


app = create_app()
