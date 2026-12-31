"""Who is asking: the tenant of the request in hand (design 3.1, 3.5, build tracker A9).

`tenant_scope("acme")` sets it for the code inside the block, including the threads LangGraph runs steps in; `current_tenant()`
reads it and refuses to answer when nothing is set, so a code path that forgot the tenant fails instead of searching everyone's
records. The storage helpers take the tenant as an explicit argument and Postgres enforces it again with row-level security.
"""
import contextvars
import re
from contextlib import contextmanager

TENANT_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]{0,62}")    # also the Pinecone namespace prefix and part of every doc_id

_tenant: contextvars.ContextVar[str | None] = contextvars.ContextVar("tenant_id", default=None)


class NoTenantError(RuntimeError):
    """A search or write ran with no tenant in scope."""


def check_tenant_id(tenant_id: str) -> str:
    if not isinstance(tenant_id, str) or not TENANT_PATTERN.fullmatch(tenant_id):
        raise ValueError(f"Not a valid tenant id: {tenant_id!r} (lowercase letters, digits, - and _, up to 63 characters)")
    return tenant_id


@contextmanager
def tenant_scope(tenant_id: str):
    token = _tenant.set(check_tenant_id(tenant_id))
    try:
        yield tenant_id
    finally:
        _tenant.reset(token)


def current_tenant() -> str:
    tenant_id = _tenant.get()
    if tenant_id is None:
        raise NoTenantError("No tenant in scope: wrap the call in tenant_scope(<tenant id>).")
    return tenant_id


def tenant_namespace(tenant_id: str, table: str) -> str:
    """One Pinecone namespace per tenant and collection: Pinecone cannot query across namespaces."""
    return f"{check_tenant_id(tenant_id)}__{table}"
