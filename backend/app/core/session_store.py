"""
Session store — holds everything for one upload session in memory:
the cleaned dataframes, their profiles, the join graph, the conversation
memory, and a per-session plan cache.

In-memory is the right scope for a PoC; the interface is small enough that a
Redis/SQLite backing store would be a drop-in replacement.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Dict, List

import pandas as pd

from .conversation import ConversationMemory
from .plan_cache import PlanCache
from .profiling import DatasetProfile, JoinEdge


@dataclass
class Session:
    session_id: str
    frames: Dict[str, pd.DataFrame] = field(default_factory=dict)
    profiles: Dict[str, DatasetProfile] = field(default_factory=dict)
    joins: List[JoinEdge] = field(default_factory=list)
    conversation: ConversationMemory = field(default_factory=ConversationMemory)
    plan_cache: PlanCache = field(default_factory=PlanCache)
    schema_hash: str = ""


class SessionStore:
    def __init__(self) -> None:
        self._sessions: Dict[str, Session] = {}

    def create(self) -> Session:
        sid = uuid.uuid4().hex[:12]
        s = Session(session_id=sid)
        self._sessions[sid] = s
        return s

    def get(self, session_id: str) -> Session | None:
        return self._sessions.get(session_id)


store = SessionStore()
