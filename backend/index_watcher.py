"""Background thread that hot-reloads the knowledge base when a refreshed index appears on disk."""

import logging
import threading
from typing import Callable, Optional

logger = logging.getLogger(__name__)


class IndexWatcher:
    """Calls `reload()` every `interval` seconds; the pipeline swaps in a new snapshot only if the
    index manifest changed and the new index loads cleanly."""

    def __init__(self, reload: Callable[[], bool], interval: float):
        self._reload = reload
        self._interval = interval
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._interval <= 0 or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="index-watcher", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                if self._reload():
                    logger.info("Knowledge base hot-reloaded from refreshed index")
            except Exception:
                logger.exception("Index reload check failed; will retry")

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
