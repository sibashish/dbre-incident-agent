"""One place that turns a secret reference into its value (design 12.3). Settings hold a reference, never the value.

    get_secret("vault:secret/data/acme/atlassian#api_token")   # a reference from a setting
    env_secret("ATLASSIAN_API_TOKEN")                           # an environment variable whose value is a literal or a reference

References: `env:NAME`, `file:/path`, `vault:<kv v2 data path>#<field>`, `awssm:<secret id or arn>#<field>`.
A bare name in get_secret() is `env:`. Importing this module reads nothing.
(Not named secrets.py: that would shadow the standard library's `secrets` module.)
"""

import json
import os
import threading
import time
from pathlib import Path
from typing import Callable, Mapping

import httpx

DEFAULT_CACHE_TTL_SECONDS = 300
K8S_TOKEN_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/token"
REFERENCE_PREFIXES = ("env:", "file:", "vault:", "awssm:")


class SecretError(RuntimeError):
    """Names the reference that failed, never a value."""


class SecretAuthError(SecretError):
    """The provider refused us (expired Vault token or lease, revoked access); one fresh attempt is worth making."""


_cache_ttl = DEFAULT_CACHE_TTL_SECONDS
_cache: dict[str, tuple[float, str]] = {}        # reference -> (expires at, value); memory only, never written out
_vault_token: tuple[float, str] | None = None    # (expires at, token) from the Kubernetes login
_lock = threading.Lock()


def configure(cache_ttl_seconds: int) -> None:
    global _cache_ttl
    _cache_ttl = cache_ttl_seconds


def clear_cache() -> None:
    global _vault_token
    with _lock:
        _cache.clear()
        _vault_token = None


def is_reference(value: str) -> bool:
    return value.startswith(REFERENCE_PREFIXES)


def env_secret(name: str, environ: Mapping[str, str] | None = None, default: str | None = None) -> str | None:
    """The value of an environment variable; if it holds a reference (`vault:...`), the secret behind it.
    A plain value is returned as is, so a laptop `.env` with literal keys keeps working."""
    environ = os.environ if environ is None else environ
    value = environ.get(name)
    if value is None or value == "":
        return default
    return get_secret(value, environ=environ) if is_reference(value) else value


def get_secret(ref: str, environ: Mapping[str, str] | None = None) -> str:
    """The secret behind `ref`. Vault and Secrets Manager values are cached for the TTL; on an auth failure the
    cached value is dropped and the provider is asked once more."""
    scheme, _, rest = ref.partition(":") if is_reference(ref) else ("env", "", ref)
    provider = PROVIDERS.get(scheme)
    if provider is None:
        raise SecretError(f"No provider for the secret reference '{ref}'")
    if scheme in ("env", "file"):                 # already local and cheap; a rotated file is picked up at each use
        return provider(rest, environ)
    with _lock:
        hit = _cache.get(ref)
        if hit and hit[0] > time.monotonic():
            return hit[1]
    try:
        value = provider(rest, environ)
    except SecretAuthError:
        _drop(ref)
        value = provider(rest, environ)           # once more, with a fresh login; a second failure propagates
    with _lock:
        _cache[ref] = (time.monotonic() + _cache_ttl, value)
    return value


def _drop(ref: str) -> None:
    global _vault_token
    with _lock:
        _cache.pop(ref, None)
        _vault_token = None


def _split_field(rest: str, ref_kind: str) -> tuple[str, str | None]:
    path, _, field = rest.partition("#")
    if not path:
        raise SecretError(f"The {ref_kind} reference '{ref_kind}:{rest}' has no path")
    return path, field or None


def _from_env(name: str, environ: Mapping[str, str] | None) -> str:
    environ = os.environ if environ is None else environ
    value = environ.get(name)
    if not value:
        raise SecretError(f"Environment variable {name} is not set (reference 'env:{name}')")
    return value


def _from_file(path: str, environ: Mapping[str, str] | None) -> str:
    try:
        return Path(path).read_text().strip()
    except OSError as error:
        raise SecretError(f"Cannot read the secret file '{path}' (reference 'file:{path}'): {error.strerror}") from None


def _vault_login(address: str, environ: Mapping[str, str]) -> str:
    """The Vault token: VAULT_TOKEN (a laptop after `vault login`), else the pod's service account exchanged for a short-lived one."""
    global _vault_token
    if environ.get("VAULT_TOKEN"):
        return environ["VAULT_TOKEN"]
    if _vault_token and _vault_token[0] > time.monotonic():
        return _vault_token[1]
    role = environ.get("VAULT_K8S_ROLE")
    if not role:
        raise SecretError("Vault needs VAULT_TOKEN (laptop) or VAULT_K8S_ROLE with a service account token (pod)")
    jwt = _from_file(environ.get("VAULT_K8S_TOKEN_PATH", K8S_TOKEN_PATH), None)
    mount = environ.get("VAULT_K8S_MOUNT", "kubernetes")
    response = httpx.post(f"{address}/v1/auth/{mount}/login", json={"role": role, "jwt": jwt}, headers=_vault_headers(None, environ), timeout=10)
    if response.status_code in (401, 403):
        raise SecretAuthError(f"Vault refused the Kubernetes login for role '{role}'")
    response.raise_for_status()
    auth = response.json()["auth"]
    with _lock:
        _vault_token = (time.monotonic() + max(auth["lease_duration"] - 30, 1), auth["client_token"])
    return auth["client_token"]


def _vault_headers(token: str | None, environ: Mapping[str, str]) -> dict[str, str]:
    headers = {"X-Vault-Token": token} if token else {}
    if environ.get("VAULT_NAMESPACE"):
        headers["X-Vault-Namespace"] = environ["VAULT_NAMESPACE"]
    return headers


def _from_vault(rest: str, environ: Mapping[str, str] | None) -> str:
    environ = os.environ if environ is None else environ
    ref = f"vault:{rest}"
    path, field = _split_field(rest, "vault")
    address = environ.get("VAULT_ADDR", "").rstrip("/")
    if not address:
        raise SecretError(f"VAULT_ADDR is not set (reference '{ref}')")
    try:
        token = _vault_login(address, environ)
        response = httpx.get(f"{address}/v1/{path.lstrip('/')}", headers=_vault_headers(token, environ), timeout=10)
    except httpx.HTTPError as error:
        raise SecretError(f"Vault is not reachable at {address} for '{ref}': {type(error).__name__}") from None
    if response.status_code in (401, 403):
        raise SecretAuthError(f"Vault refused access to '{ref}' (expired token or no policy for this path)")
    if response.status_code == 404:
        raise SecretError(f"Nothing at the Vault path for '{ref}'")
    response.raise_for_status()
    data = response.json()["data"]["data"]        # KV v2: the fields sit under data.data
    return _pick_field(data, field, ref)


def _from_awssm(rest: str, environ: Mapping[str, str] | None) -> str:
    import boto3
    from botocore.exceptions import BotoCoreError, ClientError

    environ = os.environ if environ is None else environ
    ref = f"awssm:{rest}"
    secret_id, field = _split_field(rest, "awssm")
    try:
        client = boto3.client("secretsmanager", region_name=environ.get("AWS_REGION", "us-east-1"))
        text = client.get_secret_value(SecretId=secret_id)["SecretString"]
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code", "")
        if code in ("AccessDeniedException", "ExpiredTokenException", "UnrecognizedClientException"):
            raise SecretAuthError(f"AWS refused access to '{ref}' ({code})") from None
        raise SecretError(f"Secrets Manager could not return '{ref}' ({code})") from None
    except BotoCoreError as error:
        raise SecretError(f"Secrets Manager is not reachable for '{ref}': {type(error).__name__}") from None
    if field is None:
        return text
    try:
        return _pick_field(json.loads(text), field, ref)
    except json.JSONDecodeError:
        raise SecretError(f"The secret behind '{ref}' is not JSON, so it has no field '{field}'") from None


def _pick_field(data: dict, field: str | None, ref: str) -> str:
    if field is None:
        if len(data) != 1:
            raise SecretError(f"'{ref}' has {len(data)} fields; name one after '#'")
        field = next(iter(data))
    if field not in data:
        raise SecretError(f"'{ref}' has no field '{field}'")
    return str(data[field])


PROVIDERS: dict[str, Callable[[str, Mapping[str, str] | None], str]] = {
    "env": _from_env, "file": _from_file, "vault": _from_vault, "awssm": _from_awssm,
}
