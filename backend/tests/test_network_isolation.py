"""Checks for the autouse network guard in conftest.py. No real connection is opened."""
import socket

import pytest


def test_loopback_db_port_is_blocked():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(RuntimeError, match="network blocked in tests"):
            sock.connect(("127.0.0.1", 5433))
        with pytest.raises(RuntimeError, match="network blocked in tests"):
            sock.connect_ex(("127.0.0.1", 5433))
    finally:
        sock.close()


def test_external_address_is_blocked():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(RuntimeError, match="network blocked in tests"):
            sock.connect(("8.8.8.8", 80))
    finally:
        sock.close()


def test_socketpair_still_works():
    a, b = socket.socketpair()
    try:
        a.sendall(b"ping")
        assert b.recv(4) == b"ping"
    finally:
        a.close()
        b.close()
