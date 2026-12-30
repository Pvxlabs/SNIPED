#!/usr/bin/env python3
"""Lightweight OAuth 2.1 + PKCE S256 + DCR gateway for Sniped MCP (Caddy forward_auth)."""
import base64
import hashlib
import hmac
import html
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import urllib.parse
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOST = os.environ.get("SNIPED_OAUTH_HOST", "127.0.0.1")
PORT = int(os.environ.get("SNIPED_OAUTH_PORT", "18766"))
PUBLIC_URL = os.environ.get("SNIPED_OAUTH_PUBLIC_URL", "https://sniped.proveuxs.com").rstrip("/")
RESOURCE_URL = f"{PUBLIC_URL}/api/v1/arena/mcp"
PIN_FILE = Path(os.environ.get("SNIPED_OAUTH_PIN_FILE", "/etc/sniped/mcp-oauth.pin"))
OWNER_KEY_FILE = Path(os.environ.get("SNIPED_OWNER_KEY_FILE", "/etc/sniped/mcp-owner-key"))
DB_PATH = Path(os.environ.get("SNIPED_OAUTH_DB", "/var/lib/sniped/mcp-oauth.sqlite3"))

ACCESS_TTL = 86400        # 24h
REFRESH_TTL = 86400 * 90  # 90d
CODE_TTL = 300            # 5m

ALLOWED_GOOGLE_HOSTS = {
    "oauth-redirect.googleusercontent.com",
    "oauth-redirect-sandbox.googleusercontent.com",
    "oauth-redirect-test.googleusercontent.com",
}
ALLOWED_GOOGLE_PREFIXES = ("/r/", "/a/", "/r-sandbox/", "/r-test/", "/a-sandbox/", "/a-test/")

PKCE_VERIFIER_RE = re.compile(r"^[A-Za-z0-9\-._~]{43,128}$")
CSRF_COOKIE_NAME = "sniped_oauth_csrf"
CSRF_TTL = 600

DB_LOCK = threading.Lock()
PIN_FAILS: dict[str, list[float]] = {}


def sha256_hex(val: str) -> str:
    return hashlib.sha256(val.encode("utf-8")).hexdigest()


def ct_eq(a: str, b: str) -> bool:
    return hmac.compare_digest(hashlib.sha256(a.encode("utf-8")).digest(), hashlib.sha256(b.encode("utf-8")).digest())


def verify_client_secret(submitted: str, stored_hash: str) -> bool:
    if not stored_hash:
        return True
    return hmac.compare_digest(sha256_hex(submitted), stored_hash)


def is_valid_pkce_verifier(verifier: str) -> bool:
    return isinstance(verifier, str) and bool(PKCE_VERIFIER_RE.fullmatch(verifier))


def is_allowed_redirect_uri(uri: str) -> bool:
    try:
        p = urllib.parse.urlsplit(uri)
    except Exception:
        return False
    if p.scheme != "https" or p.fragment:
        return False
    return p.netloc in ALLOWED_GOOGLE_HOSTS and any(p.path.startswith(pre) for pre in ALLOWED_GOOGLE_PREFIXES)


def verify_pin(submitted: str) -> bool:
    try:
        expected = PIN_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return False
    if len(expected) < 8:
        return False
    return ct_eq(expected, submitted.strip())


def read_owner_api_key() -> str:
    try:
        return OWNER_KEY_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def check_pin_rate_limit(ip: str) -> bool:
    now = time.time()
    with DB_LOCK:
        hits = [t for t in PIN_FAILS.get(ip, []) if now - t < 300]
        PIN_FAILS[ip] = hits
        return len(hits) < 5


def record_pin_fail(ip: str) -> None:
    now = time.time()
    with DB_LOCK:
        hits = [t for t in PIN_FAILS.get(ip, []) if now - t < 300]
        hits.append(now)
        PIN_FAILS[ip] = hits


def init_db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    try:
        os.chmod(DB_PATH, 0o600)
    except OSError:
        pass
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS oauth_clients (
            client_id TEXT PRIMARY KEY,
            client_secret_hash TEXT,
            client_name TEXT,
            redirect_uris_json TEXT NOT NULL,
            created_at INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS oauth_codes (
            code_hash TEXT PRIMARY KEY,
            client_id TEXT NOT NULL,
            redirect_uri TEXT NOT NULL,
            code_challenge TEXT NOT NULL,
            code_challenge_method TEXT NOT NULL,
            scope TEXT NOT NULL,
            expires_at INTEGER NOT NULL,
            used INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS oauth_tokens (
            token_hash TEXT PRIMARY KEY,
            token_type TEXT NOT NULL,
            client_id TEXT NOT NULL,
            scope TEXT NOT NULL,
            expires_at INTEGER NOT NULL,
            revoked INTEGER NOT NULL DEFAULT 0
        );
        """
    )
    conn.commit()
    return conn


CONN = init_db()


def protected_resource_metadata() -> dict:
    return {
        "resource": RESOURCE_URL,
        "authorization_servers": [PUBLIC_URL],
        "resource_name": "Sniped",
        "logo_uri": f"{PUBLIC_URL}/favicon.png",
        "bearer_methods_supported": ["header"],
        "scopes_supported": ["mcp"],
        "issuer": PUBLIC_URL,
        "authorization_endpoint": f"{PUBLIC_URL}/oauth/authorize",
        "token_endpoint": f"{PUBLIC_URL}/oauth/token",
        "registration_endpoint": f"{PUBLIC_URL}/oauth/register",
        "response_types_supported": ["code"],
        "grant_types_supported": ["authorization_code", "refresh_token"],
        "code_challenge_methods_supported": ["S256"],
        "token_endpoint_auth_methods_supported": ["none", "client_secret_post", "client_secret_basic"],
    }


def authorization_server_metadata() -> dict:
    return {
        "issuer": PUBLIC_URL,
        "logo_uri": f"{PUBLIC_URL}/favicon.png",
        "authorization_endpoint": f"{PUBLIC_URL}/oauth/authorize",
        "token_endpoint": f"{PUBLIC_URL}/oauth/token",
        "registration_endpoint": f"{PUBLIC_URL}/oauth/register",
        "response_types_supported": ["code"],
        "response_modes_supported": ["query"],
        "grant_types_supported": ["authorization_code", "refresh_token"],
        "code_challenge_methods_supported": ["S256"],
        "token_endpoint_auth_methods_supported": ["none", "client_secret_post", "client_secret_basic"],
        "scopes_supported": ["mcp"],
    }


def render_authorize_html(client_name: str, query_str: str, error_msg: str = "", csrf_token: str = "") -> str:
    err_html = f'<p class="err">{html.escape(error_msg)}</p>' if error_msg else ""
    action = f"/oauth/authorize?{query_str}" if query_str else "/oauth/authorize"
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Sniped MCP Authorization</title>
  <link rel="icon" type="image/png" href="/favicon.png">
  <style>
    body{{margin:0;min-height:100vh;display:grid;place-items:center;background:#080b0d;color:#e6edf3;font:14px/1.5 -apple-system,BlinkMacSystemFont,sans-serif}}
    form{{width:340px;padding:24px;border:1px solid #1f2933;border-radius:14px;background:#101518;box-sizing:border-box}}
    .hdr{{display:flex;align-items:center;gap:12px;margin-bottom:14px}}
    .hdr img{{width:32px;height:32px;border-radius:8px}}
    h1{{margin:0;font-size:16px;font-weight:600}}
    .sub{{margin:0 0 16px;color:#8b949e;font-size:13px}}
    label{{display:block;margin-bottom:6px;font-size:12px;color:#9da7b3}}
    input{{width:100%;padding:10px 12px;border:1px solid #30363d;border-radius:8px;background:#0a0e10;color:#e6edf3;font-size:14px;box-sizing:border-box}}
    button{{margin-top:14px;width:100%;padding:10px;border:0;border-radius:8px;background:#c8ff3d;color:#0a0e10;font-weight:600;font-size:14px;cursor:pointer}}
    .err{{margin:0 0 12px;padding:8px 10px;border-radius:8px;background:#3b161b;color:#ffb4b4;font-size:12px}}
  </style>
</head>
<body>
  <form method="POST" action="{html.escape(action)}">
    <input type="hidden" name="csrf_token" value="{html.escape(csrf_token)}">
    <div class="hdr"><img src="/favicon.png" alt="Sniped"><h1>Authorize Sniped MCP</h1></div>
    <p class="sub">Client: {html.escape(client_name)}</p>
    {err_html}
    <label for="pin">Owner Authorization PIN</label>
    <input id="pin" name="pin" type="password" autocomplete="off" required autofocus>
    <button type="submit">Authorize</button>
  </form>
</body>
</html>"""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, status: int, body: bytes, content_type: str | None = None, headers: dict | None = None):
        self.send_response(status)
        if content_type:
            self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if headers:
            for k, v in headers.items():
                self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD" and body:
            self.wfile.write(body)

    def _json(self, status: int, obj: dict, headers: dict | None = None):
        hdrs = {"Access-Control-Allow-Origin": "*", "Cache-Control": "no-store"}
        if headers:
            hdrs.update(headers)
        self._send(status, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8", hdrs)

    def _html(self, status: int, text: str, headers: dict | None = None):
        hdrs = {
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
            "Cache-Control": "no-store",
            "Content-Security-Policy": "default-src 'none'; img-src 'self'; style-src 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'",
        }
        if headers:
            hdrs.update(headers)
        self._send(status, text.encode("utf-8"), "text/html; charset=utf-8", hdrs)

    def _request_scheme(self) -> str:
        forwarded_proto = self.headers.get("X-Forwarded-Proto", "").split(",")[0].strip().lower()
        if forwarded_proto in ("http", "https"):
            return forwarded_proto
        host = (self.headers.get("Host") or "").strip()
        public_parts = urllib.parse.urlsplit(PUBLIC_URL)
        if host and host == public_parts.netloc:
            return public_parts.scheme or "http"
        return "http"

    def _allowed_origins(self) -> set[str]:
        origins: set[str] = set()
        public_parts = urllib.parse.urlsplit(PUBLIC_URL)
        if public_parts.scheme and public_parts.netloc:
            origins.add(f"{public_parts.scheme}://{public_parts.netloc}".lower())
        host = (self.headers.get("Host") or "").strip()
        if host:
            origins.add(f"{self._request_scheme()}://{host}".lower())
        return origins

    def _request_origin_allowed(self) -> bool:
        allowed = self._allowed_origins()
        origin_header = self.headers.get("Origin")
        if origin_header is not None and origin_header.strip():
            candidate = origin_header.strip().rstrip("/").lower()
            return candidate in allowed
        referer = self.headers.get("Referer")
        if referer:
            parts = urllib.parse.urlsplit(referer.strip())
            if parts.scheme and parts.netloc:
                candidate = f"{parts.scheme}://{parts.netloc}".lower()
                return candidate in allowed
        return False

    def _cookie_value(self, name: str) -> str:
        raw = self.headers.get("Cookie", "")
        if not raw:
            return ""
        try:
            jar = SimpleCookie()
            jar.load(raw)
        except Exception:
            return ""
        morsel = jar.get(name)
        return morsel.value if morsel else ""

    def _csrf_cookie_header(self, token: str) -> str:
        parts = [
            f"{CSRF_COOKIE_NAME}={token}",
            "Path=/oauth/authorize",
            "HttpOnly",
            "SameSite=Lax",
            f"Max-Age={CSRF_TTL}",
        ]
        if self._request_scheme() == "https":
            parts.append("Secure")
        return "; ".join(parts)

    def _read_body(self) -> bytes:
        n = int(self.headers.get("Content-Length", "0") or "0")
        if n <= 0 or n > 131072:
            return b""
        return self.rfile.read(n)

    def _client_ip(self) -> str:
        return self.headers.get("CF-Connecting-IP") or self.headers.get("X-Forwarded-For") or self.client_address[0]

    def do_OPTIONS(self):
        self._send(
            204,
            b"",
            headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "GET, POST, HEAD, OPTIONS",
                "Access-Control-Allow-Headers": "Authorization, Content-Type, Accept, X-API-Key, MCP-Protocol-Version, Mcp-Session-Id",
            },
        )

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path.rstrip("/") or "/"

        if path in (
            "/.well-known/oauth-protected-resource",
            "/.well-known/oauth-protected-resource/api/v1/arena/mcp",
            "/api/v1/arena/mcp/.well-known/oauth-protected-resource",
        ):
            return self._json(200, protected_resource_metadata())

        if path in (
            "/.well-known/oauth-authorization-server",
            "/.well-known/oauth-authorization-server/api/v1/arena/mcp",
            "/api/v1/arena/mcp/.well-known/oauth-authorization-server",
            "/.well-known/openid-configuration",
            "/.well-known/openid-configuration/api/v1/arena/mcp",
            "/api/v1/arena/mcp/.well-known/openid-configuration",
        ):
            return self._json(200, authorization_server_metadata())

        if path == "/oauth/verify":
            return self._handle_verify()

        if path == "/oauth/authorize":
            return self._handle_authorize_get(parsed.query)

        return self._json(404, {"error": "not_found"})

    def do_POST(self):
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path.rstrip("/") or "/"

        if path == "/oauth/register":
            return self._handle_register()
        if path == "/oauth/authorize":
            return self._handle_authorize_post(parsed.query)
        if path == "/oauth/token":
            return self._handle_token()
        return self._json(404, {"error": "not_found"})

    def _unauthorized(self):
        challenge = f'Bearer resource_metadata="{PUBLIC_URL}/.well-known/oauth-protected-resource"'
        return self._json(401, {"error": "unauthorized"}, headers={"WWW-Authenticate": challenge})

    def _handle_verify(self):
        orig_uri = self.headers.get("X-Forwarded-Uri", "")
        orig_q = urllib.parse.parse_qs(urllib.parse.urlsplit(orig_uri).query)
        auth = self.headers.get("Authorization", "")
        x_api_key = self.headers.get("X-API-Key", "")
        owner_key = read_owner_api_key()

        # 1. Check OAuth 2.1 access token (sniped_at_...)
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        if token.startswith("sniped_at_"):
            now = int(time.time())
            th = sha256_hex(token)
            with DB_LOCK:
                row = CONN.execute(
                    "SELECT expires_at, revoked FROM oauth_tokens WHERE token_hash=? AND token_type='access'",
                    (th,),
                ).fetchone()
            if row and row[1] == 0 and row[0] > now and owner_key:
                return self._send(
                    200,
                    b"",
                    headers={"Authorization": f"Bearer {owner_key}", "Cache-Control": "no-store"},
                )
            return self._unauthorized()

        # 2. Explicit static API key whitelist (?api_key=, X-API-Key, or Bearer).
        # Only the configured owner key is trusted; arbitrary unknown Bearer values
        # must never fall through as authenticated.
        candidate = ""
        if orig_q.get("api_key"):
            candidate = orig_q["api_key"][0]
        elif x_api_key:
            candidate = x_api_key
        elif token:
            candidate = token
        if candidate:
            if owner_key and ct_eq(candidate, owner_key):
                hdrs = {"Cache-Control": "no-store"}
                if auth:
                    hdrs["Authorization"] = auth
                return self._send(200, b"", headers=hdrs)
            return self._unauthorized()

        # 3. Unauthenticated -> trigger RFC 9728 OAuth 2.1 discovery
        return self._unauthorized()

    def _handle_register(self):
        raw = self._read_body()
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            return self._json(400, {"error": "invalid_client_metadata"})
        if not isinstance(data, dict):
            return self._json(400, {"error": "invalid_client_metadata"})
        uris = data.get("redirect_uris")
        if not isinstance(uris, list) or not uris or len(uris) > 16:
            return self._json(400, {"error": "invalid_redirect_uri"})
        clean_uris = []
        for u in uris:
            if not isinstance(u, str) or not is_allowed_redirect_uri(u.strip()):
                return self._json(400, {"error": "invalid_redirect_uri", "error_description": "redirect_uri not permitted"})
            if u.strip() not in clean_uris:
                clean_uris.append(u.strip())
        client_name = data.get("client_name")
        if not isinstance(client_name, str) or not client_name.strip():
            client_name = "MCP Client"
        client_name = client_name.strip()[:120]
        auth_method = data.get("token_endpoint_auth_method", "none")
        if auth_method not in ("none", "client_secret_post", "client_secret_basic"):
            auth_method = "none"

        client_id = "sniped_cli_" + secrets.token_hex(12)
        client_secret = None
        secret_hash = None
        if auth_method != "none":
            client_secret = "sniped_sec_" + secrets.token_urlsafe(24)
            secret_hash = sha256_hex(client_secret)
        now = int(time.time())
        with DB_LOCK:
            CONN.execute(
                "INSERT INTO oauth_clients (client_id, client_secret_hash, client_name, redirect_uris_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (client_id, secret_hash, client_name, json.dumps(clean_uris), now),
            )
            CONN.commit()
        resp = {
            "client_id": client_id,
            "client_id_issued_at": now,
            "client_name": client_name,
            "redirect_uris": clean_uris,
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
            "token_endpoint_auth_method": auth_method,
        }
        if client_secret:
            resp["client_secret"] = client_secret
            resp["client_secret_expires_at"] = 0
        return self._json(201, resp)

    def _validate_auth_params(self, query_str: str):
        q = urllib.parse.parse_qs(query_str, keep_blank_values=False)
        client_id = (q.get("client_id") or [""])[0].strip()
        redirect_uri = (q.get("redirect_uri") or [""])[0].strip()
        response_type = (q.get("response_type") or [""])[0].strip()
        code_challenge = (q.get("code_challenge") or [""])[0].strip()
        code_method = (q.get("code_challenge_method") or [""])[0].strip()
        state = (q.get("state") or [""])[0]
        scope = (q.get("scope") or ["mcp"])[0].strip() or "mcp"
        if response_type != "code" or not client_id or not redirect_uri or not code_challenge or code_method != "S256":
            return None, "Invalid OAuth authorization parameters."
        if not is_allowed_redirect_uri(redirect_uri):
            return None, "Redirect URI is not permitted."
        with DB_LOCK:
            row = CONN.execute(
                "SELECT client_name, redirect_uris_json FROM oauth_clients WHERE client_id=?",
                (client_id,),
            ).fetchone()
        if not row:
            return None, "Unknown client_id."
        allowed = json.loads(row[1])
        if redirect_uri not in allowed:
            return None, "Redirect URI mismatch."
        return {
            "client_id": client_id,
            "client_name": row[0] or client_id,
            "redirect_uri": redirect_uri,
            "code_challenge": code_challenge,
            "code_challenge_method": code_method,
            "state": state,
            "scope": scope,
        }, None

    def _handle_authorize_get(self, query_str: str):
        info, err = self._validate_auth_params(query_str)
        if err:
            return self._json(400, {"error": "invalid_request", "error_description": err})
        csrf_token = secrets.token_urlsafe(32)
        body = render_authorize_html(info["client_name"], query_str, csrf_token=csrf_token)
        return self._html(200, body, headers={"Set-Cookie": self._csrf_cookie_header(csrf_token)})

    def _handle_authorize_post(self, query_str: str):
        raw_body = self._read_body()
        info, err = self._validate_auth_params(query_str)
        if err:
            return self._json(400, {"error": "invalid_request", "error_description": err})
        if not self._request_origin_allowed():
            return self._json(403, {"error": "invalid_request", "error_description": "Cross-origin authorization request rejected."})
        form = urllib.parse.parse_qs(raw_body.decode("utf-8", "replace"))
        csrf_form = (form.get("csrf_token") or [""])[0]
        csrf_cookie = self._cookie_value(CSRF_COOKIE_NAME)
        if not csrf_form or not csrf_cookie or not ct_eq(csrf_form, csrf_cookie):
            return self._json(403, {"error": "invalid_request", "error_description": "Invalid CSRF token."})
        ip = self._client_ip()
        if not check_pin_rate_limit(ip):
            return self._html(429, render_authorize_html(info["client_name"], query_str, "Too many failed attempts. Try again in 5 minutes.", csrf_token=csrf_form))
        pin = (form.get("pin") or [""])[0]
        if not verify_pin(pin):
            record_pin_fail(ip)
            return self._html(401, render_authorize_html(info["client_name"], query_str, "Invalid Owner PIN.", csrf_token=csrf_form))
        code = "sniped_code_" + secrets.token_urlsafe(24)
        now = int(time.time())
        with DB_LOCK:
            CONN.execute(
                "INSERT INTO oauth_codes (code_hash, client_id, redirect_uri, code_challenge, code_challenge_method, scope, expires_at, used) VALUES (?, ?, ?, ?, ?, ?, ?, 0)",
                (sha256_hex(code), info["client_id"], info["redirect_uri"], info["code_challenge"], "S256", info["scope"], now + CODE_TTL),
            )
            CONN.commit()
        sep = "&" if "?" in info["redirect_uri"] else "?"
        loc = f"{info['redirect_uri']}{sep}code={urllib.parse.quote(code, safe='')}"
        if info["state"]:
            loc += f"&state={urllib.parse.quote(info['state'], safe='')}"
        return self._send(302, b"", headers={"Location": loc, "Cache-Control": "no-store"})

    def _handle_token(self):
        raw = self._read_body().decode("utf-8", "replace")
        ct = self.headers.get("Content-Type", "").lower()
        if "application/json" in ct:
            try:
                data = json.loads(raw)
                params = {k: str(v) for k, v in data.items() if v is not None}
            except Exception:
                return self._json(400, {"error": "invalid_request"})
        else:
            q = urllib.parse.parse_qs(raw, keep_blank_values=False)
            params = {k: v[0] for k, v in q.items() if v}

        grant_type = params.get("grant_type", "")
        client_id = params.get("client_id", "")
        client_secret = params.get("client_secret", "")
        auth_hdr = self.headers.get("Authorization", "")
        if auth_hdr.lower().startswith("basic "):
            try:
                dec = base64.b64decode(auth_hdr[6:].strip()).decode("utf-8")
                if ":" in dec:
                    b_id, b_sec = dec.split(":", 1)
                    client_id = client_id or urllib.parse.unquote_plus(b_id)
                    client_secret = client_secret or urllib.parse.unquote_plus(b_sec)
            except Exception:
                pass

        now = int(time.time())
        if grant_type == "authorization_code":
            code = params.get("code", "")
            redirect_uri = params.get("redirect_uri", "")
            verifier = params.get("code_verifier", "")
            if not code or not verifier or not client_id or not redirect_uri:
                return self._json(400, {"error": "invalid_request"})
            if not is_valid_pkce_verifier(verifier):
                return self._json(400, {"error": "invalid_grant"})
            ch = sha256_hex(code)
            with DB_LOCK:
                row = CONN.execute(
                    "SELECT client_id, redirect_uri, code_challenge, code_challenge_method, scope, expires_at, used FROM oauth_codes WHERE code_hash=?",
                    (ch,),
                ).fetchone()
                if not row or row[6] != 0 or row[5] <= now:
                    return self._json(400, {"error": "invalid_grant"})
                c_id, stored_redir, stored_chal, stored_method, scope, _, _ = row
                if client_id != c_id or redirect_uri != stored_redir:
                    return self._json(400, {"error": "invalid_grant"})
                if stored_method != "S256":
                    return self._json(400, {"error": "invalid_grant"})
                expected_chal = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")
                if not ct_eq(expected_chal, stored_chal):
                    return self._json(400, {"error": "invalid_grant"})
                cli = CONN.execute("SELECT client_secret_hash FROM oauth_clients WHERE client_id=?", (c_id,)).fetchone()
                if not cli:
                    return self._json(400, {"error": "invalid_grant"})
                if cli[0] and not verify_client_secret(client_secret, cli[0]):
                    return self._json(401, {"error": "invalid_client"})
                CONN.execute("UPDATE oauth_codes SET used=1 WHERE code_hash=?", (ch,))
                access = "sniped_at_" + secrets.token_urlsafe(32)
                refresh = "sniped_rt_" + secrets.token_urlsafe(32)
                CONN.execute(
                    "INSERT INTO oauth_tokens (token_hash, token_type, client_id, scope, expires_at, revoked) VALUES (?, 'access', ?, ?, ?, 0)",
                    (sha256_hex(access), c_id, scope, now + ACCESS_TTL),
                )
                CONN.execute(
                    "INSERT INTO oauth_tokens (token_hash, token_type, client_id, scope, expires_at, revoked) VALUES (?, 'refresh', ?, ?, ?, 0)",
                    (sha256_hex(refresh), c_id, scope, now + REFRESH_TTL),
                )
                CONN.commit()
            return self._json(
                200,
                {
                    "access_token": access,
                    "token_type": "Bearer",
                    "expires_in": ACCESS_TTL,
                    "refresh_token": refresh,
                    "scope": scope,
                },
            )

        if grant_type == "refresh_token":
            rt = params.get("refresh_token", "")
            if not rt or not client_id:
                return self._json(400, {"error": "invalid_request"})
            rh = sha256_hex(rt)
            with DB_LOCK:
                row = CONN.execute(
                    "SELECT client_id, scope, expires_at, revoked FROM oauth_tokens WHERE token_hash=? AND token_type='refresh'",
                    (rh,),
                ).fetchone()
                if not row or row[3] != 0 or row[2] <= now:
                    return self._json(400, {"error": "invalid_grant"})
                c_id, scope, _, _ = row
                if client_id != c_id:
                    return self._json(400, {"error": "invalid_grant"})
                cli = CONN.execute("SELECT client_secret_hash FROM oauth_clients WHERE client_id=?", (c_id,)).fetchone()
                if not cli:
                    return self._json(400, {"error": "invalid_grant"})
                if cli[0] and not verify_client_secret(client_secret, cli[0]):
                    return self._json(401, {"error": "invalid_client"})
                CONN.execute("UPDATE oauth_tokens SET revoked=1 WHERE token_hash=?", (rh,))
                access = "sniped_at_" + secrets.token_urlsafe(32)
                refresh = "sniped_rt_" + secrets.token_urlsafe(32)
                CONN.execute(
                    "INSERT INTO oauth_tokens (token_hash, token_type, client_id, scope, expires_at, revoked) VALUES (?, 'access', ?, ?, ?, 0)",
                    (sha256_hex(access), c_id, scope, now + ACCESS_TTL),
                )
                CONN.execute(
                    "INSERT INTO oauth_tokens (token_hash, token_type, client_id, scope, expires_at, revoked) VALUES (?, 'refresh', ?, ?, ?, 0)",
                    (sha256_hex(refresh), c_id, scope, now + REFRESH_TTL),
                )
                CONN.commit()
            return self._json(
                200,
                {
                    "access_token": access,
                    "token_type": "Bearer",
                    "expires_in": ACCESS_TTL,
                    "refresh_token": refresh,
                    "scope": scope,
                },
            )

        return self._json(400, {"error": "unsupported_grant_type"})


if __name__ == "__main__":
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"sniped-mcp-oauth listening on {HOST}:{PORT} public={PUBLIC_URL}", flush=True)
    srv.serve_forever()
