"""Bounded TTL per-conversation history store.

History is used ONLY by the follow-up query rewriter, never as a source of facts.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict


class ConversationMemory:
    """Thread-safe bounded LRU+TTL conversation memory."""

    def __init__(
        self,
        *,
        max_turns: int = 6,
        ttl_seconds: int = 1800,
        max_conversations: int = 500,
    ) -> None:
        self.max_turns = max_turns
        self.ttl_seconds = ttl_seconds
        self.max_conversations = max_conversations
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[float, list[dict[str, str]]]] = OrderedDict()

    def _evict_expired(self, now: float) -> None:
        expired = [cid for cid, (ts, _) in self._store.items() if now - ts > self.ttl_seconds]
        for cid in expired:
            del self._store[cid]

    def get(self, conversation_id: str) -> list[dict[str, str]]:
        now = time.monotonic()
        with self._lock:
            self._evict_expired(now)
            entry = self._store.get(conversation_id)
            if entry is None:
                return []
            self._store.move_to_end(conversation_id)
            return list(entry[1])

    def append(self, conversation_id: str, user_msg: str, assistant_msg: str) -> None:
        now = time.monotonic()
        with self._lock:
            self._evict_expired(now)
            existing = list(self._store.get(conversation_id, (now, []))[1])
            existing.append({"role": "user", "content": user_msg})
            existing.append({"role": "assistant", "content": assistant_msg})
            # Keep last `max_turns` pairs (= 2 * max_turns messages).
            max_msgs = self.max_turns * 2
            if len(existing) > max_msgs:
                existing = existing[-max_msgs:]
            self._store[conversation_id] = (now, existing)
            self._store.move_to_end(conversation_id)
            while len(self._store) > self.max_conversations:
                self._store.popitem(last=False)

    def reset(self, conversation_id: str) -> None:
        with self._lock:
            self._store.pop(conversation_id, None)
