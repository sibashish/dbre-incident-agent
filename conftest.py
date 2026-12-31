"""Every test runs as the default tenant, as the CLI does; tests that look at isolation open their own scope inside."""
import pytest

from tenancy import tenant_scope


@pytest.fixture(autouse=True)
def default_tenant():
    with tenant_scope("acme"):
        yield
