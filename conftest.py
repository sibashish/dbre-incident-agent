"""Every test runs as the default tenant, as the CLI does; tests that look at isolation open their own scope inside."""
import pytest

from tenancy import tenant_scope


@pytest.fixture(autouse=True, scope="module")
def default_tenant_for_module_fixtures():
    """The evals build their results in module-scoped fixtures, which run before any function-scoped fixture."""
    with tenant_scope("acme"):
        yield


@pytest.fixture(autouse=True)
def default_tenant():
    with tenant_scope("acme"):
        yield
