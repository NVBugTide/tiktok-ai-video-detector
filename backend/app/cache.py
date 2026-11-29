"""Thread-safe in-memory cache for prediction results, with a size limit and an expiry time."""
import threading
import time
from collections import OrderedDict
from typing import Any


class ResultCache:
    def __init__(self, max_items: int, ttl_seconds: int):
        self._max_items = max_items
        self._ttl_seconds = ttl_seconds
        self._items: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Any | None:
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                return None

            stored_at, value = entry
            if time.monotonic() - stored_at > self._ttl_seconds:
                del self._items[key]
                return None

            self._items.move_to_end(key)
            return value

    def put(self, key: str, value: Any) -> None:
        if self._max_items <= 0:
            return

        with self._lock:
            self._items[key] = (time.monotonic(), value)
            self._items.move_to_end(key)
            while len(self._items) > self._max_items:
                self._items.popitem(last=False)

    def __len__(self) -> int:
        return len(self._items)
