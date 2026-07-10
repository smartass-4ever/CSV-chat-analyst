"""
Conversation memory (memory #2 — the multi-turn layer).

This is deliberately separate from the data-understanding layer. Its whole job
is context+intent for follow-ups: remembering what was just asked and what the
last result was, so "now break it down by category" resolves against real state.

Kept intentionally lightweight — a working-memory record of recent turns plus a
small set of tracked entities (columns/filters the user has referenced). The
full stratified/graph memory system this is modelled on lives elsewhere as a
larger design; a right-sized version is the correct call for this scope.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class Turn:
    question: str
    intent_summary: str
    generated_code: str
    result_summary: str


@dataclass
class ConversationMemory:
    turns: List[Turn] = field(default_factory=list)
    # working memory: entities the user has referenced (column -> last value/filter)
    entities: Dict[str, Any] = field(default_factory=dict)

    def record(self, turn: Turn, entities: Dict[str, Any] | None = None) -> None:
        self.turns.append(turn)
        if entities:
            self.entities.update(entities)

    def context_for_planner(self, max_turns: int = 3) -> str:
        """A compact briefing so the planner can resolve references like 'it'."""
        if not self.turns:
            return "(no prior turns)"
        lines = []
        for t in self.turns[-max_turns:]:
            lines.append(f"- Q: {t.question}\n  intent: {t.intent_summary}\n  result: {t.result_summary}")
        if self.entities:
            ents = ", ".join(f"{k}={v}" for k, v in self.entities.items())
            lines.append(f"- active references: {ents}")
        return "\n".join(lines)
