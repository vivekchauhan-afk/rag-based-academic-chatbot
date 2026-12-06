"""Process-wide singletons: the RAG pipeline and the persistence store, created once per process."""

from typing import Optional

from backend.store import AppStore
from config import APP_DB_PATH
from pipeline.rag_pipeline import RAGPipeline


class AppContainer:
    pipeline: Optional[RAGPipeline] = None
    store: Optional[AppStore] = None


container = AppContainer()


def get_pipeline() -> RAGPipeline:
    if container.pipeline is None:
        container.pipeline = RAGPipeline()
    return container.pipeline


def get_store() -> AppStore:
    if container.store is None:
        container.store = AppStore(APP_DB_PATH)
    return container.store
