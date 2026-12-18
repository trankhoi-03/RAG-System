"""Test isolation: never load backend/.env, never touch a real DB or the network."""
import ipaddress
import socket

import pytest

try:
    import psycopg2
except ImportError:  # pragma: no cover - psycopg2 is optional for unit tests
    psycopg2 = None

ENV_VARS_TO_CLEAR = (
    "LLM_MODEL",
    "GROQ_API_KEY",
    "DB_NAME",
    "DB_USER",
    "DB_PASSWORD",
    "DB_HOST",
    "DB_PORT",
)

# Loopback connections to these ports are blocked as well (Postgres, MySQL, dev servers).
BLOCKED_PORTS = {5432, 5433, 3306, 8000, 5173}


def _blocked(*args, **kwargs):
    raise RuntimeError("network blocked in tests")


def _is_loopback_host(host):
    if isinstance(host, bytes):
        host = host.decode("ascii", "ignore")
    if not isinstance(host, str):
        return False
    h = host.strip().lower()
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h.split("%", 1)[0]).is_loopback
    except ValueError:
        return False


def _check_allowed(address):
    host, port = None, None
    if isinstance(address, tuple) and address:
        host = address[0]
        if len(address) > 1:
            port = address[1]
    else:
        host = address
    if not _is_loopback_host(host) or port in BLOCKED_PORTS:
        raise RuntimeError("network blocked in tests")


@pytest.fixture(autouse=True)
def _isolate_environment(monkeypatch):
    # main.py calls load_dotenv() at import time; make it a no-op so backend/.env is never read.
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    for name in ENV_VARS_TO_CLEAR:
        monkeypatch.delenv(name, raising=False)

    # psycopg2 uses libpq (C), not Python sockets; DB isolation relies on this patch.
    if psycopg2 is not None:
        def _blocked_db(*args, **kwargs):
            raise RuntimeError("database access blocked in tests")

        monkeypatch.setattr(psycopg2, "connect", _blocked_db)

    # Block outgoing network calls. Do not patch socket.socket itself: asyncio/anyio on
    # Windows needs socketpair, whose self-pipe connects over loopback (allowed below).
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def _guarded_connect(self, address):
        _check_allowed(address)
        return real_connect(self, address)

    def _guarded_connect_ex(self, address):
        _check_allowed(address)
        return real_connect_ex(self, address)

    monkeypatch.setattr(socket.socket, "connect", _guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _guarded_connect_ex)
    monkeypatch.setattr(socket, "create_connection", _blocked)
    monkeypatch.setattr(socket, "getaddrinfo", _blocked)
