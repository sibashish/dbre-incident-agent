"""Does a document apply to the engineer's situation? The core calls `applies_to_situation()`; this is the database pack's
answer (engine and version). Other packs supply their own (effective date and jurisdiction for legal).

Plain code, no LLM: a document that names no range, or a situation without a version, is `unknown`, never `no`.
"""
from dataclasses import dataclass
from typing import Literal

Applicability = Literal["yes", "no", "unknown"]


@dataclass(frozen=True)
class Situation:
    engine: str | None = None
    engine_version: str | None = None   # "8.0.36", "16"; None when not given or ambiguous


def version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def version_in_range(version: str, low: str | None, high: str | None) -> bool:
    """`low` and `high` are inclusive and match by prefix: "8.0" as the high bound covers 8.0.36; "16" covers 16.2."""
    key = version_key(version)
    if low and key[: len(version_key(low))] < version_key(low):
        return False
    if high and key[: len(version_key(high))] > version_key(high):
        return False
    return True


def applies_to_situation(metadata: dict, situation: Situation) -> Applicability:
    """Checks the record's `engines` and its `applies_to` range ({"min": "8.0", "max": "8.0.22"}, either bound optional)."""
    engines = set(metadata.get("engines", []))
    if situation.engine and engines and situation.engine not in engines:
        return "no"
    applies_to = metadata.get("applies_to")
    if not applies_to or not situation.engine_version:
        return "unknown"
    return "yes" if version_in_range(situation.engine_version, applies_to.get("min"), applies_to.get("max")) else "no"
