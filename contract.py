"""The API contract for a screen with one box per kind of record (design W3.2, W3.10, build tracker A8).

The page asks `GET /sources` which boxes exist and which have a checkbox, sends the ticked ones with the question
(`POST /incidents` `{"symptom": ..., "sources": [...]}`), then reads each box on its own from
`GET /incidents/{thread_id}/boxes/{box}` and the AI answer from `GET /incidents/{thread_id}/answer`. A box is one `SearchSource`,
so a new table is a new box with no change here. Everything in a box is shown as stored; the check, when there is one, is
beside the item, never blended into it. `references` on the incident response stays as it was (the same text for the CLI).
"""
from typing import Literal

from pydantic import BaseModel, Field

from config import AppConfig
from dbre.gate import search_sources
from vectordb_rag_troubleshooting import detect_stale_records, select_approved

BOX_STATES = ("found", "empty", "not_searched")


class SourceInfo(BaseModel):
    name: str = Field(description="The box name, as used in `sources` and in /incidents/{id}/boxes/{name}.")
    label: str
    always_searched: bool = Field(description="False: show a checkbox, off until ticked.")


class SourcesResponse(BaseModel):
    sources: list[SourceInfo]


class BoxItem(BaseModel):
    id: str
    title: str
    category: str = ""
    status: str = ""
    last_updated: str = ""
    link: str = ""
    owner: str | None = None
    warnings: list[str] = Field(default_factory=list, description="Staleness warnings, as in Section 1.")
    text: str = Field(description="The record as stored, not rewritten.")
    checked: bool = Field(False, description="True for the one record the ticket or document check ran on; the others are listed as not checked.")
    check: dict | None = Field(None, description="The typed check result for that record (verdict, evidence, notes); absent when no check ran.")
    live: str = Field("", description="Which copy the check read (live or stored), when a live lookup was made.")


class BoxResponse(BaseModel):
    thread_id: str
    box: str
    label: str
    state: Literal["found", "empty", "not_searched"] = Field(description="empty: searched, nothing approved (N/A on screen). not_searched: the box was not ticked.")
    items: list[BoxItem]


class AnswerResponse(BaseModel):
    thread_id: str
    guidance: str = Field(description="The AI answer: general model knowledge, not checked against the internal records.")
    searched: list[str] = Field(description="The boxes this question searched, so a wrong answer can be told from a box that was not ticked.")


class UnknownBox(ValueError):
    pass


def list_sources(cfg: AppConfig) -> SourcesResponse:
    return SourcesResponse(sources=[SourceInfo(name=s.name, label=s.heading or s.name, always_searched=not s.optional) for s in search_sources(cfg)])


def check_chosen(cfg: AppConfig, chosen: list[str]) -> list[str]:
    """The ticked boxes, or UnknownBox when one is not an optional box of this deployment."""
    optional = {s.name for s in search_sources(cfg) if s.optional}
    unknown = sorted(set(chosen) - optional)
    if unknown:
        raise UnknownBox(f"Not a box with a checkbox: {', '.join(unknown)}. Choose from: {', '.join(sorted(optional)) or 'none'}.")
    return list(dict.fromkeys(chosen))


def build_box(thread_id: str, box: str, state: dict, cfg: AppConfig) -> BoxResponse:
    sources = search_sources(cfg)
    source = next((s for s in sources if s.name == box), None)
    if source is None:
        raise UnknownBox(f"No box named {box}. Boxes: {', '.join(s.name for s in sources)}.")
    label = source.heading or source.name
    searched = state.get("searched")
    if searched is None:   # an incident saved before the contract: everything non-optional was searched
        searched = [s.name for s in sources if not s.optional]
    if box not in searched:
        return BoxResponse(thread_id=thread_id, box=box, label=label, state="not_searched", items=[])
    records = select_approved(state["gate"], sources, state["hits"])[box] if "gate" in state else []
    if source.id_key == "jira_ref":
        checked_id, check, live = state.get("ticket_check_id"), state.get("ticket_check"), state.get("ticket_live", "")
    elif source.id_key == "standard_id":
        checked_id, check, live = state.get("document_check_id"), state.get("document_check"), state.get("document_live", "")
    else:
        checked_id, check, live = None, None, ""
    owners = {row["doc_id"]: row.get("owner") for row in state.get("source_rows", [])}
    items = []
    for record in records:
        meta = record["metadata"]
        record_id = str(meta.get(source.id_key) or record.get("id") or "N/A")
        is_checked = check is not None and record_id == checked_id
        items.append(BoxItem(
            id=record_id, title=record["title"], category=record.get("category") or "", status=meta.get("status", ""),
            last_updated=meta.get("last_updated", ""), link=meta.get("jira_url") or meta.get("confluence_url") or "",
            owner=next((o for doc_id, o in owners.items() if doc_id.endswith(f":{record_id}") and o), None),
            warnings=detect_stale_records(meta, None, cfg.display.stale_after_days), text=record["content"],
            checked=is_checked, check=check.model_dump() if is_checked else None, live=live if is_checked else ""))
    return BoxResponse(thread_id=thread_id, box=box, label=label, state="found" if items else "empty", items=items)


def build_answer(thread_id: str, state: dict, cfg: AppConfig) -> AnswerResponse:
    searched = state.get("searched") or [s.name for s in search_sources(cfg) if not s.optional]
    return AnswerResponse(thread_id=thread_id, guidance=state.get("guidance") or "", searched=searched)
