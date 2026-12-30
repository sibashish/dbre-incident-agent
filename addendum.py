"""Addendum (design 8a, step 7): the approved records that did not get a check, listed in a line each, no LLM.

Section 1 shows and checks the top ticket; the other gate-approved records come here, marked "not checked", a page at a time
(`display.page_size`) with `/more` for the next page. The rows are saved in the graph state, so paging survives follow-ups.
"""


def to_addendum_row(record: dict) -> dict:
    meta = record["metadata"]
    return {
        "id": meta.get("jira_ref") or meta.get("standard_id") or "N/A",
        "title": record["title"],
        "status": meta.get("status", ""),
        "last_updated": meta.get("last_updated", ""),
        "link": meta.get("jira_url") or meta.get("confluence_url") or "",
    }


def compose_addendum_page(rows: list[dict], start: int, page_size: int) -> str:
    """The rows from `start` for one page, then a hint when more remain. Empty string when `start` is past the end."""
    page = rows[start:start + page_size]
    if not page:
        return ""
    lines = [f"  {row['id']} | {row['status'] or 'status unknown'} | updated {row['last_updated'] or 'unknown'} | "
             f"{row['title']} | {row['link'] or 'no link'} | not checked" for row in page]
    left = len(rows) - (start + len(page))
    if left:
        lines.append(f"  +{left} more: /more")
    return "\n".join(lines)


def compose_addendum(rows: list[dict], shown: int, page_size: int) -> str:
    """The first page, under its heading (Section 1 appends this below the checks)."""
    body = compose_addendum_page(rows, shown, page_size)
    return f"\nOther approved records (not checked, no AI used):\n{body}" if body else ""
