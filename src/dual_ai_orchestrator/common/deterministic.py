"""Deterministic stub for AI semantic judgment (spec task 1.1 scaffolding).

Property tests must stay focused on control-plane and orchestration invariants,
not on model output quality. Per the design Testing Strategy, AI semantic
judgments (e.g. "is this correlation written as causation?") are replaced by a
deterministic, scripted stub so that 100+ Hypothesis iterations are cheap and
repeatable.

This placeholder offers a tiny keyed lookup. Later tasks extend it (or wrap it)
with the concrete verdict shapes (Triage, Verifier_Verdict, Hallucination_Flag,
etc.) as those Pydantic types come online in task 1.2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DeterministicJudgmentStub:
    """Return scripted, deterministic verdicts for keyed semantic questions.

    Parameters
    ----------
    verdicts:
        Mapping of question key -> scripted verdict value.
    default:
        Value returned when a key is missing (defaults to ``None``).
    """

    verdicts: dict[str, Any] = field(default_factory=dict)
    default: Any = None
    queries: list[str] = field(default_factory=list, init=False)

    def judge(self, key: str) -> Any:
        """Return the scripted verdict for ``key`` (records the query)."""
        self.queries.append(key)
        return self.verdicts.get(key, self.default)

    @property
    def query_count(self) -> int:
        return len(self.queries)

    def reset(self) -> None:
        self.queries.clear()
