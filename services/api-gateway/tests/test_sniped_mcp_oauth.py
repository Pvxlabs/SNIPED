"""Security regression tests for deploy/sniped-mcp-oauth.py (OAuth 2.1 + PKCE S256)."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import re
import secrets
import sys
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "deploy" / "sniped-mcp-oauth.py"

REDIRECT_URI = "https://oauth-redirect.googleusercontent.com/r/sniped-test"
PIN = "correct-horse-battery-pin"
OWNER_KEY = "dl_ak_owner_static_test_key_1234567890"


def _s256(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _make_verifier() -> str:
    return secrets.token_urlsafe(48)


@dataclass
class OAuthHarness:
    module: Any
    client: httpx.Client
    base_url: str
    tmp_path: Path

    def register_client(
        self,
        *,
        redirect_uris: list[str] | None = None,
        auth_method: str = "none",
    ) -> dict[str, Any]:
        response = self.client.post(
            "/oauth/register",
            json={
                "client_name": "OAuth Security Test Client",
                "redirect_uris": redirect_uris or [REDIRECT_URI],
                "token_endpoint_auth_method": auth_method,
            },
        )
        assert response.status_code == 201, response.text
        return response.json()


@pytest.fixture()
def oauth_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "oauth.sqlite3"
    pin_file = tmp_path / "mcp-oauth.pin"
    owner_key_file = tmp_path / "mcp-owner-key"
    pin_file.write_text(PIN + "\n", encoding="utf-8")
    owner_key_file.write_text(OWNER_KEY + "\n", encoding="utf-8")
    monkeypatch.setenv("SNIPED_OAUTH_DB", str(db_path))
    monkeypatch.setenv("SNIPED_OAUTH_PIN_FILE", str(pin_file))
    monkeypatch.setenv("SNIPED_OWNER_KEY_FILE", str(owner_key_file))
    monkeypatch.setenv("SNIPED_OAUTH_PUBLIC_URL", "https://sniped.test")

    module_name = f"sniped_mcp_oauth_test_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    server = ThreadingHTTPServer(("127.0.0.1", 0), module.Handler)
    port = server.server_address[1]
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.05},
        daemon=True,
    )
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    client = httpx.Client(
        base_url=base_url,
        follow_redirects=False,
        timeout=5.0,
        trust_env=False,
    )
    harness = OAuthHarness(module=module, client=client, base_url=base_url, tmp_path=tmp_path)
    try:
        yield harness
    finally:
        client.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        try:
            module.CONN.close()
        except Exception:
            pass
        sys.modules.pop(module_name, None)


def _authorize_query(
    client_id: str,
    *,
    challenge: str | None = None,
    method: str | None = "S256",
    redirect_uri: str = REDIRECT_URI,
    state: str = "state-123",
) -> str:
    params: dict[str, str] = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "state": state,
        "scope": "mcp",
    }
    if challenge is not None:
        params["code_challenge"] = challenge
    if method is not None:
        params["code_challenge_method"] = method
    return urllib.parse.urlencode(params)


def _get_authorize_form(harness: OAuthHarness, query_string: str) -> tuple[str, str]:
    response = harness.client.get(f"/oauth/authorize?{query_string}")
    assert response.status_code == 200, response.text
    match = re.search(r'name="csrf_token" value="([^"]+)"', response.text)
    assert match is not None, response.text
    csrf_token = match.group(1)
    set_cookie = response.headers.get("set-cookie", "")
    assert "HttpOnly" in set_cookie
    assert "SameSite=Lax" in set_cookie or "SameSite=Strict" in set_cookie
    cookie_header = set_cookie.split(";", 1)[0]
    # Tests manage the CSRF cookie explicitly to simulate missing/cross-site requests.
    harness.client.cookies.clear()
    return csrf_token, cookie_header


def _post_authorize(
    harness: OAuthHarness,
    query_string: str,
    *,
    pin: str = PIN,
    csrf_token: str = "",
    cookie_header: str = "",
    origin: str | None = "__default__",
    referer: str | None = None,
    include_csrf: bool = True,
) -> httpx.Response:
    form = {"pin": pin}
    if include_csrf:
        form["csrf_token"] = csrf_token
    headers: dict[str, str] = {}
    if origin == "__default__":
        headers["Origin"] = harness.base_url
    elif origin is not None:
        headers["Origin"] = origin
    if referer is not None:
        headers["Referer"] = referer
    if cookie_header:
        headers["Cookie"] = cookie_header
    return harness.client.post(
        f"/oauth/authorize?{query_string}",
        data=form,
        headers=headers,
    )


def _issue_code(
    harness: OAuthHarness,
    client_id: str,
    *,
    verifier: str | None = None,
    redirect_uri: str = REDIRECT_URI,
    state: str = "state-123",
) -> tuple[str, str]:
    if verifier is None:
        verifier = _make_verifier()
    query = _authorize_query(
        client_id,
        challenge=_s256(verifier),
        redirect_uri=redirect_uri,
        state=state,
    )
    csrf_token, cookie_header = _get_authorize_form(harness, query)
    response = _post_authorize(
        harness,
        query,
        csrf_token=csrf_token,
        cookie_header=cookie_header,
    )
    assert response.status_code == 302, response.text
    location = response.headers["location"]
    assert location.startswith(redirect_uri + "?")
    parsed = urllib.parse.parse_qs(urllib.parse.urlsplit(location).query)
    assert parsed["state"] == [state]
    return parsed["code"][0], verifier


def _issue_tokens(
    harness: OAuthHarness,
    client_id: str,
    *,
    client_secret: str | None = None,
) -> dict[str, Any]:
    code, verifier = _issue_code(harness, client_id)
    data = {
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": REDIRECT_URI,
        "client_id": client_id,
        "code_verifier": verifier,
    }
    if client_secret is not None:
        data["client_secret"] = client_secret
    response = harness.client.post("/oauth/token", data=data)
    assert response.status_code == 200, response.text
    return response.json()


def _refresh(
    harness: OAuthHarness,
    refresh_token: str,
    client_id: str,
    *,
    client_secret: str | None = None,
    auth: tuple[str, str] | None = None,
) -> httpx.Response:
    data = {
        "grant_type": "refresh_token",
        "refresh_token": refresh_token,
        "client_id": client_id,
    }
    if client_secret is not None:
        data["client_secret"] = client_secret
    return harness.client.post("/oauth/token", data=data, auth=auth)


def _swap_code(
    harness: OAuthHarness,
    *,
    code: str,
    verifier: str,
    client_id: str | None,
    redirect_uri: str | None,
    client_secret: str | None = None,
) -> httpx.Response:
    data: dict[str, str] = {
        "grant_type": "authorization_code",
        "code": code,
        "code_verifier": verifier,
    }
    if client_id is not None:
        data["client_id"] = client_id
    if redirect_uri is not None:
        data["redirect_uri"] = redirect_uri
    if client_secret is not None:
        data["client_secret"] = client_secret
    return harness.client.post("/oauth/token", data=data)


def _expire_code(harness: OAuthHarness, code: str) -> None:
    with harness.module.DB_LOCK:
        harness.module.CONN.execute(
            "UPDATE oauth_codes SET expires_at=? WHERE code_hash=?",
            (int(time.time()) - 1, harness.module.sha256_hex(code)),
        )
        harness.module.CONN.commit()


def _expire_token(harness: OAuthHarness, token: str, token_type: str) -> None:
    with harness.module.DB_LOCK:
        harness.module.CONN.execute(
            "UPDATE oauth_tokens SET expires_at=? WHERE token_hash=? AND token_type=?",
            (int(time.time()) - 1, harness.module.sha256_hex(token), token_type),
        )
        harness.module.CONN.commit()


def test_authorization_code_is_single_use_and_replay_rejected(oauth_env: OAuthHarness) -> None:
    client = oauth_env.register_client()
    code, verifier = _issue_code(oauth_env, client["client_id"])

    first = _swap_code(
        oauth_env,
        code=code,
        verifier=verifier,
        client_id=client["client_id"],
        redirect_uri=REDIRECT_URI,
    )
    assert first.status_code == 200, first.text
    tokens = first.json()
    assert tokens["access_token"].startswith("sniped_at_")
    assert tokens["refresh_token"].startswith("sniped_rt_")

    replay = _swap_code(
        oauth_env,
        code=code,
        verifier=verifier,
        client_id=client["client_id"],
        redirect_uri=REDIRECT_URI,
    )
    assert replay.status_code == 400
    assert replay.json()["error"] == "invalid_grant"


def test_authorization_code_ttl_expiry_rejected(oauth_env: OAuthHarness) -> None:
    assert oauth_env.module.CODE_TTL == 300
    client = oauth_env.register_client()
    code, verifier = _issue_code(oauth_env, client["client_id"])
    _expire_code(oauth_env, code)

    response = _swap_code(
        oauth_env,
        code=code,
        verifier=verifier,
        client_id=client["client_id"],
        redirect_uri=REDIRECT_URI,
    )
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_grant"


def test_pkce_s256_requires_exact_verifier_match(oauth_env: OAuthHarness) -> None:
    client = oauth_env.register_client()
    code, verifier = _issue_code(oauth_env, client["client_id"])

    wrong = _swap_code(
        oauth_env,
        code=code,
        verifier=_make_verifier(),
        client_id=client["client_id"],
        redirect_uri=REDIRECT_URI,
    )
    assert wrong.status_code == 400
    assert wrong.json()["error"] == "invalid_grant"

    exact = _swap_code(
        oauth_env,
        code=code,
        verifier=verifier,
        client_id=client["client_id"],
        redirect_uri=REDIRECT_URI,
    )
    assert exact.status_code == 200, exact.text


def test_pkce_missing_challenge_rejected(oauth_env: OAuthHarness) -> None:
    client = oauth_env.register_client()
    query = _authorize_query(client["client_id"], challenge=None, method="S256")
    response = oauth_env.client.get(f"/oauth/authorize?{query}")
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_request"


@pytest.mark.parametrize("method", ["plain", None])
def test_pkce_non_s256_or_missing_method_rejected(
    oauth_env: OAuthHarness,
    method: str | None,
) -> None:
    client = oauth_env.register_client()
    query = _authorize_query(client["client_id"], challenge=_s256(_make_verifier()), method=method)
    response = oauth_env.client.get(f"/oauth/authorize?{query}")
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_request"


@pytest.mark.parametrize("verifier", ["a" * 42, "a" * 129])
def test_pkce_verifier_invalid_length_rejected(oauth_env: OAuthHarness, verifier: str) -> None:
    client = oauth_env.register_client()
    code, _ = _issue_code(oauth_env, client["client_id"], verifier=verifier)
    response = _swap_code(
        oauth_env,
        code=code,
        verifier=verifier,
        client_id=client["client_id"],
        redirect_uri=REDIRECT_URI,
    )
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_grant"


@pytest.mark.parametrize("verifier", ["a" * 43, "A" * 128])
def test_pkce_verifier_boundary_lengths_accepted(oauth_env: OAuthHarness, verifier: str) -> None:
    client = oauth_env.register_client()
    code, _ = _issue_code(oauth_env, client["client_id"], verifier=verifier)
    response = _swap_code(
        oauth_env,
        code=code,
        verifier=verifier,
        client_id=client["client_id"],
        redirect_uri=REDIRECT_URI,
    )
    assert response.status_code == 200, response.text


def test_pkce_verifier_invalid_charset_rejected(oauth_env: OAuthHarness) -> None:
    client = oauth_env.register_client()
    verifier = "a" * 49 + "!$+"
    code, _ = _issue_code(oauth_env, client["client_id"], verifier=verifier)
    response = _swap_code(
        oauth_env,
        code=code,
        verifier=verifier,
        client_id=client["client_id"],
        redirect_uri=REDIRECT_URI,
    )
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_grant"


@pytest.mark.parametrize(
    "mutated_redirect",
    [REDIRECT_URI + "/extra", REDIRECT_URI[:-1], REDIRECT_URI + "?x=1"],
    ids=["prefix-suffix", "truncated", "extra-query"],
)
def test_redirect_uri_requires_exact_character_match(
    oauth_env: OAuthHarness,
    mutated_redirect: str,
) -> None:
    client = oauth_env.register_client()
    code, verifier = _issue_code(oauth_env, client["client_id"])
    response = _swap_code(
        oauth_env,
        code=code,
        verifier=verifier,
        client_id=client["client_id"],
        redirect_uri=mutated_redirect,
    )
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_grant"


def test_redirect_uri_omitted_rejected(oauth_env: OAuthHarness) -> None:
    client = oauth_env.register_client()
    code, verifier = _issue_code(oauth_env, client["client_id"])
    response = _swap_code(
        oauth_env,
        code=code,
        verifier=verifier,
        client_id=client["client_id"],
        redirect_uri=None,
    )
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_request"


def test_client_id_mismatch_rejected(oauth_env: OAuthHarness) -> None:
    client = oauth_env.register_client()
    other = oauth_env.register_client()
    code, verifier = _issue_code(oauth_env, client["client_id"])
    response = _swap_code(
        oauth_env,
        code=code,
        verifier=verifier,
        client_id=other["client_id"],
        redirect_uri=REDIRECT_URI,
    )
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_grant"


def test_client_id_omitted_rejected(oauth_env: OAuthHarness) -> None:
    client = oauth_env.register_client()
    code, verifier = _issue_code(oauth_env, client["client_id"])
    response = _swap_code(
        oauth_env,
        code=code,
        verifier=verifier,
        client_id=None,
        redirect_uri=REDIRECT_URI,
    )
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_request"


def test_refresh_grant_requires_matching_client_id(oauth_env: OAuthHarness) -> None:
    client = oauth_env.register_client()
    tokens = _issue_tokens(oauth_env, client["client_id"])

    omitted = oauth_env.client.post(
        "/oauth/token",
        data={"grant_type": "refresh_token", "refresh_token": tokens["refresh_token"]},
    )
    assert omitted.status_code == 400
    assert omitted.json()["error"] == "invalid_request"

    mismatch = _refresh(oauth_env, tokens["refresh_token"], "sniped_cli_wrong_client")
    assert mismatch.status_code == 400
    assert mismatch.json()["error"] == "invalid_grant"

    accepted = _refresh(oauth_env, tokens["refresh_token"], client["client_id"])
    assert accepted.status_code == 200, accepted.text


def test_refresh_token_rotation_rejects_replay(oauth_env: OAuthHarness) -> None:
    client = oauth_env.register_client()
    tokens = _issue_tokens(oauth_env, client["client_id"])

    rotated = _refresh(oauth_env, tokens["refresh_token"], client["client_id"])
    assert rotated.status_code == 200, rotated.text
    new_tokens = rotated.json()
    assert new_tokens["refresh_token"] != tokens["refresh_token"]
    assert new_tokens["access_token"] != tokens["access_token"]

    replay = _refresh(oauth_env, tokens["refresh_token"], client["client_id"])
    assert replay.status_code == 400
    assert replay.json()["error"] == "invalid_grant"

    next_rotation = _refresh(oauth_env, new_tokens["refresh_token"], client["client_id"])
    assert next_rotation.status_code == 200, next_rotation.text


def test_refresh_token_expiry_rejected(oauth_env: OAuthHarness) -> None:
    client = oauth_env.register_client()
    tokens = _issue_tokens(oauth_env, client["client_id"])
    _expire_token(oauth_env, tokens["refresh_token"], "refresh")

    response = _refresh(oauth_env, tokens["refresh_token"], client["client_id"])
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_grant"


def test_confidential_client_secret_checked_on_code_and_refresh(
    oauth_env: OAuthHarness,
) -> None:
    client = oauth_env.register_client(auth_method="client_secret_basic")
    client_id = client["client_id"]
    client_secret = client["client_secret"]
    code, verifier = _issue_code(oauth_env, client_id)

    wrong_code_secret = _swap_code(
        oauth_env,
        code=code,
        verifier=verifier,
        client_id=client_id,
        redirect_uri=REDIRECT_URI,
        client_secret="sniped_sec_wrong",
    )
    assert wrong_code_secret.status_code == 401
    assert wrong_code_secret.json()["error"] == "invalid_client"

    # Secret auth via HTTP Basic works and the failed attempt did not consume the code.
    basic_exchange = oauth_env.client.post(
        "/oauth/token",
        data={
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": REDIRECT_URI,
            "client_id": client_id,
            "code_verifier": verifier,
        },
        auth=(client_id, client_secret),
    )
    assert basic_exchange.status_code == 200, basic_exchange.text
    tokens = basic_exchange.json()

    missing_secret = _refresh(oauth_env, tokens["refresh_token"], client_id)
    assert missing_secret.status_code == 401
    assert missing_secret.json()["error"] == "invalid_client"

    wrong_secret = _refresh(
        oauth_env,
        tokens["refresh_token"],
        client_id,
        client_secret="sniped_sec_wrong",
    )
    assert wrong_secret.status_code == 401
    assert wrong_secret.json()["error"] == "invalid_client"

    accepted = _refresh(
        oauth_env,
        tokens["refresh_token"],
        client_id,
        client_secret=client_secret,
    )
    assert accepted.status_code == 200, accepted.text


def test_verify_valid_access_token_forwards_owner_key(oauth_env: OAuthHarness) -> None:
    client = oauth_env.register_client()
    tokens = _issue_tokens(oauth_env, client["client_id"])

    response = oauth_env.client.get(
        "/oauth/verify",
        headers={"Authorization": f"Bearer {tokens['access_token']}"},
    )
    assert response.status_code == 200
    assert response.headers["authorization"] == f"Bearer {OWNER_KEY}"
    assert response.headers["cache-control"] == "no-store"


def test_verify_expired_access_token_returns_401(oauth_env: OAuthHarness) -> None:
    client = oauth_env.register_client()
    tokens = _issue_tokens(oauth_env, client["client_id"])
    _expire_token(oauth_env, tokens["access_token"], "access")

    response = oauth_env.client.get(
        "/oauth/verify",
        headers={"Authorization": f"Bearer {tokens['access_token']}"},
    )
    assert response.status_code == 401
    assert "www-authenticate" in response.headers


def test_verify_forged_sniped_access_token_returns_401(oauth_env: OAuthHarness) -> None:
    response = oauth_env.client.get(
        "/oauth/verify",
        headers={"Authorization": "Bearer sniped_at_forged_token_value"},
    )
    assert response.status_code == 401
    assert response.json()["error"] == "unauthorized"


@pytest.mark.parametrize("bearer", ["opaque-unknown-token", "dl_ak_forged_key", "wrong-owner"])
def test_verify_unknown_non_sniped_bearer_returns_401(
    oauth_env: OAuthHarness,
    bearer: str,
) -> None:
    response = oauth_env.client.get(
        "/oauth/verify",
        headers={"Authorization": f"Bearer {bearer}"},
    )
    assert response.status_code == 401
    assert response.json()["error"] == "unauthorized"


def test_verify_owner_static_api_key_whitelist_preserved(oauth_env: OAuthHarness) -> None:
    bearer_owner = oauth_env.client.get(
        "/oauth/verify",
        headers={"Authorization": f"Bearer {OWNER_KEY}"},
    )
    assert bearer_owner.status_code == 200
    assert bearer_owner.headers["authorization"] == f"Bearer {OWNER_KEY}"

    x_api_key = oauth_env.client.get("/oauth/verify", headers={"X-API-Key": OWNER_KEY})
    assert x_api_key.status_code == 200

    query_owner = oauth_env.client.get(
        "/oauth/verify",
        headers={
            "X-Forwarded-Uri": "/api/v1/arena/mcp?api_key="
            + urllib.parse.quote(OWNER_KEY, safe="")
        },
    )
    assert query_owner.status_code == 200

    unknown_x_api_key = oauth_env.client.get(
        "/oauth/verify",
        headers={"X-API-Key": "dl_ak_not_the_owner_key"},
    )
    assert unknown_x_api_key.status_code == 401


def test_authorize_csrf_token_and_cookie_required(oauth_env: OAuthHarness) -> None:
    client = oauth_env.register_client()
    query = _authorize_query(client["client_id"], challenge=_s256(_make_verifier()))
    csrf_token, cookie_header = _get_authorize_form(oauth_env, query)

    missing_form_token = _post_authorize(
        oauth_env,
        query,
        csrf_token=csrf_token,
        cookie_header=cookie_header,
        include_csrf=False,
    )
    assert missing_form_token.status_code == 403
    assert missing_form_token.json()["error"] == "invalid_request"

    mismatched_token = _post_authorize(
        oauth_env,
        query,
        csrf_token="not-the-issued-token",
        cookie_header=cookie_header,
    )
    assert mismatched_token.status_code == 403

    missing_cookie = _post_authorize(
        oauth_env,
        query,
        csrf_token=csrf_token,
        cookie_header="",
    )
    assert missing_cookie.status_code == 403


def test_authorize_rejects_cross_origin_and_missing_origin(oauth_env: OAuthHarness) -> None:
    client = oauth_env.register_client()
    query = _authorize_query(client["client_id"], challenge=_s256(_make_verifier()))
    csrf_token, cookie_header = _get_authorize_form(oauth_env, query)

    bad_origin = _post_authorize(
        oauth_env,
        query,
        csrf_token=csrf_token,
        cookie_header=cookie_header,
        origin="https://evil.example",
    )
    assert bad_origin.status_code == 403

    bad_origin_with_matching_referer = _post_authorize(
        oauth_env,
        query,
        csrf_token=csrf_token,
        cookie_header=cookie_header,
        origin="https://evil.example",
        referer=oauth_env.base_url + "/oauth/authorize",
    )
    assert bad_origin_with_matching_referer.status_code == 403

    missing_origin_and_referer = _post_authorize(
        oauth_env,
        query,
        csrf_token=csrf_token,
        cookie_header=cookie_header,
        origin=None,
        referer=None,
    )
    assert missing_origin_and_referer.status_code == 403

    bad_referer = _post_authorize(
        oauth_env,
        query,
        csrf_token=csrf_token,
        cookie_header=cookie_header,
        origin=None,
        referer="https://evil.example/oauth/authorize",
    )
    assert bad_referer.status_code == 403

    good_referer = _post_authorize(
        oauth_env,
        query,
        csrf_token=csrf_token,
        cookie_header=cookie_header,
        origin=None,
        referer=oauth_env.base_url + "/oauth/authorize",
    )
    assert good_referer.status_code == 302


def test_authorize_cookie_attributes_and_full_oauth_flow(oauth_env: OAuthHarness) -> None:
    client = oauth_env.register_client()
    client_id = client["client_id"]
    verifier = _make_verifier()
    query = _authorize_query(
        client_id,
        challenge=_s256(verifier),
        state="e2e-state",
    )

    get_response = oauth_env.client.get(f"/oauth/authorize?{query}")
    assert get_response.status_code == 200
    set_cookie = get_response.headers["set-cookie"]
    assert "HttpOnly" in set_cookie
    assert "SameSite=Lax" in set_cookie
    assert "Path=/oauth/authorize" in set_cookie
    match = re.search(r'name="csrf_token" value="([^"]+)"', get_response.text)
    assert match is not None
    csrf_token = match.group(1)
    cookie_header = set_cookie.split(";", 1)[0]
    oauth_env.client.cookies.clear()

    post_response = _post_authorize(
        oauth_env,
        query,
        csrf_token=csrf_token,
        cookie_header=cookie_header,
    )
    assert post_response.status_code == 302, post_response.text
    location = post_response.headers["location"]
    assert location.startswith(REDIRECT_URI + "?")
    parsed = urllib.parse.parse_qs(urllib.parse.urlsplit(location).query)
    assert parsed["state"] == ["e2e-state"]
    code = parsed["code"][0]

    exchange = _swap_code(
        oauth_env,
        code=code,
        verifier=verifier,
        client_id=client_id,
        redirect_uri=REDIRECT_URI,
    )
    assert exchange.status_code == 200, exchange.text
    tokens = exchange.json()

    verify = oauth_env.client.get(
        "/oauth/verify",
        headers={"Authorization": f"Bearer {tokens['access_token']}"},
    )
    assert verify.status_code == 200
    assert verify.headers["authorization"] == f"Bearer {OWNER_KEY}"

    refresh = _refresh(oauth_env, tokens["refresh_token"], client_id)
    assert refresh.status_code == 200, refresh.text
    assert refresh.json()["refresh_token"] != tokens["refresh_token"]
