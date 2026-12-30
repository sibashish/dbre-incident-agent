"""secret_resolver: references, caching, one retry after a refusal, and that errors never carry a value. Vault is faked at httpx."""
import httpx
import pytest

import secret_resolver as sr


@pytest.fixture(autouse=True)
def fresh():
    sr.clear_cache()
    sr.configure(300)
    yield
    sr.clear_cache()


def fake_vault(monkeypatch, responses, calls):
    """Each GET pops the next (status, json) from `responses`; `calls` records the headers used."""
    def get(url, headers=None, timeout=None):
        calls.append((url, dict(headers or {})))
        status, body = responses.pop(0)
        return httpx.Response(status, json=body, request=httpx.Request("GET", url))
    monkeypatch.setattr(sr.httpx, "get", get)


KV = {"data": {"data": {"api_token": "tok-1", "email": "a@b.c"}}}
VAULT_ENV = {"VAULT_ADDR": "http://vault:8200", "VAULT_TOKEN": "root"}


def test_a_bare_name_is_an_environment_variable():
    assert sr.get_secret("MY_KEY", environ={"MY_KEY": "abc"}) == "abc"
    assert sr.get_secret("env:MY_KEY", environ={"MY_KEY": "abc"}) == "abc"


def test_a_missing_variable_names_the_reference_only():
    with pytest.raises(sr.SecretError, match="env:MY_KEY"):
        sr.get_secret("env:MY_KEY", environ={})


def test_file_is_read_each_time_so_a_rotated_file_is_picked_up(tmp_path):
    path = tmp_path / "token"
    path.write_text("one\n")
    assert sr.get_secret(f"file:{path}") == "one"
    path.write_text("two\n")
    assert sr.get_secret(f"file:{path}") == "two"


def test_a_literal_in_the_environment_is_returned_as_is_and_a_reference_is_resolved(tmp_path):
    path = tmp_path / "t"
    path.write_text("from-file")
    env = {"A": "literal-value", "B": f"file:{path}", "C": ""}
    assert sr.env_secret("A", env) == "literal-value"
    assert sr.env_secret("B", env) == "from-file"
    assert sr.env_secret("C", env, default="d") == "d" and sr.env_secret("MISSING", env) is None


def test_vault_kv_v2_field_and_the_headers(monkeypatch):
    calls = []
    fake_vault(monkeypatch, [(200, KV)], calls)
    env = {**VAULT_ENV, "VAULT_NAMESPACE": "team"}
    assert sr.get_secret("vault:secret/data/acme/atlassian#api_token", environ=env) == "tok-1"
    url, headers = calls[0]
    assert url == "http://vault:8200/v1/secret/data/acme/atlassian"
    assert headers == {"X-Vault-Token": "root", "X-Vault-Namespace": "team"}


def test_a_vault_value_is_cached_for_the_ttl(monkeypatch):
    calls = []
    fake_vault(monkeypatch, [(200, KV)], calls)
    ref = "vault:secret/data/acme/atlassian#api_token"
    assert sr.get_secret(ref, environ=VAULT_ENV) == sr.get_secret(ref, environ=VAULT_ENV) == "tok-1"
    assert len(calls) == 1


def test_after_the_ttl_the_value_is_fetched_again(monkeypatch):
    calls = []
    fake_vault(monkeypatch, [(200, KV), (200, {"data": {"data": {"api_token": "tok-2"}}})], calls)
    ref = "vault:secret/data/acme/atlassian#api_token"
    sr.configure(0)
    assert sr.get_secret(ref, environ=VAULT_ENV) == "tok-1"
    assert sr.get_secret(ref, environ=VAULT_ENV) == "tok-2"


def test_a_refusal_drops_the_cache_and_retries_once(monkeypatch):
    calls = []
    fake_vault(monkeypatch, [(403, {"errors": ["permission denied"]}), (200, KV)], calls)
    assert sr.get_secret("vault:secret/data/acme/atlassian#api_token", environ=VAULT_ENV) == "tok-1"
    assert len(calls) == 2


def test_a_second_refusal_is_an_error_naming_the_reference_not_a_value(monkeypatch):
    fake_vault(monkeypatch, [(403, {}), (403, {})], [])
    with pytest.raises(sr.SecretAuthError, match="vault:secret/data/acme/atlassian#api_token"):
        sr.get_secret("vault:secret/data/acme/atlassian#api_token", environ=VAULT_ENV)


def test_an_unknown_path_or_field_is_a_clear_error(monkeypatch):
    fake_vault(monkeypatch, [(404, {}), (200, KV)], [])
    with pytest.raises(sr.SecretError, match="Nothing at the Vault path"):
        sr.get_secret("vault:secret/data/none#x", environ=VAULT_ENV)
    with pytest.raises(sr.SecretError, match="no field 'nope'"):
        sr.get_secret("vault:secret/data/acme/atlassian#nope", environ=VAULT_ENV)


def test_no_field_needs_a_single_field_secret(monkeypatch):
    fake_vault(monkeypatch, [(200, KV)], [])
    with pytest.raises(sr.SecretError, match="name one after"):
        sr.get_secret("vault:secret/data/acme/atlassian", environ=VAULT_ENV)


def test_vault_without_an_address_or_a_login_is_a_clear_error():
    with pytest.raises(sr.SecretError, match="VAULT_ADDR"):
        sr.get_secret("vault:secret/data/x#y", environ={})
    with pytest.raises(sr.SecretError, match="VAULT_TOKEN"):
        sr.get_secret("vault:secret/data/x#y", environ={"VAULT_ADDR": "http://v"})


def test_a_pod_logs_in_with_its_service_account_and_reuses_the_token(monkeypatch, tmp_path):
    jwt = tmp_path / "jwt"
    jwt.write_text("sa-jwt")
    posts, calls = [], []

    def post(url, json=None, headers=None, timeout=None):
        posts.append((url, json))
        return httpx.Response(200, json={"auth": {"client_token": "short-lived", "lease_duration": 3600}}, request=httpx.Request("POST", url))

    monkeypatch.setattr(sr.httpx, "post", post)
    fake_vault(monkeypatch, [(200, KV), (200, KV)], calls)
    env = {"VAULT_ADDR": "http://vault:8200", "VAULT_K8S_ROLE": "agent", "VAULT_K8S_TOKEN_PATH": str(jwt)}
    sr.get_secret("vault:secret/data/a#api_token", environ=env)
    sr.get_secret("vault:secret/data/b#api_token", environ=env)
    assert posts == [("http://vault:8200/v1/auth/kubernetes/login", {"role": "agent", "jwt": "sa-jwt"})]
    assert [h["X-Vault-Token"] for _, h in calls] == ["short-lived", "short-lived"]


def test_awssm_returns_a_json_field(monkeypatch):
    import boto3

    class Client:
        def get_secret_value(self, SecretId):
            assert SecretId == "arn:aws:secretsmanager:us-east-1:1:secret:x"
            return {"SecretString": '{"password": "pw"}'}

    monkeypatch.setattr(boto3, "client", lambda *a, **k: Client())
    assert sr.get_secret("awssm:arn:aws:secretsmanager:us-east-1:1:secret:x#password") == "pw"


def test_a_fake_provider_replaces_a_real_one_in_tests(monkeypatch):
    monkeypatch.setitem(sr.PROVIDERS, "vault", lambda rest, environ: f"fake-{rest}")
    assert sr.get_secret("vault:a/b#c") == "fake-a/b#c"


def test_token_shapes_are_redacted_from_text_sent_out():
    from vectordb_rag_troubleshooting import redact_secrets
    text = "used hvs.CAESIabcdefghijklmnopqrstuv and sk-ant-api03-abcdefghijklmnopqrstu and pcsk_abcdefghijklmnopqrstuvwx"
    clean, count = redact_secrets(text)
    assert count >= 3 and "hvs." not in clean and "sk-ant" not in clean and "pcsk_" not in clean
