from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from src.tools.web import fetch_public_page


def test_redirect_resolves_each_host_and_uses_the_checked_address(monkeypatch):
    dns = {"first.example": "93.184.216.34", "second.example": "1.1.1.1"}
    requests = []

    def resolve(host, port, **_):
        return [(0, 0, 0, "", (dns[host], port))]

    @contextmanager
    def respond(parsed, hostname, port, addresses, headers, budget):
        requests.append((hostname, addresses, port))
        if hostname == "first.example":
            yield SimpleNamespace(status=302, headers={"Location": "https://second.example/result"})
        else:
            yield SimpleNamespace(status=200, headers={}, stream=lambda *_a, **_kw: iter([b"result"]))

    monkeypatch.setattr("src.tools.web.socket.getaddrinfo", resolve)
    monkeypatch.setattr("src.tools.web._public_response", respond)
    assert fetch_public_page("https://first.example/", {}) == ("result", "https://second.example/result")
    assert requests == [("first.example", ["93.184.216.34"], 443), ("second.example", ["1.1.1.1"], 443)]


def test_fetch_stops_reading_an_oversized_response(monkeypatch):
    monkeypatch.setattr("src.tools.web.MAX_RESPONSE_BYTES", 4)
    monkeypatch.setattr("src.tools.web.socket.getaddrinfo", lambda *_, **__: [(0, 0, 0, "", ("93.184.216.34", 443))])
    closed = []

    def chunks(*_args, **_kwargs):
        yield b"hello"
        raise AssertionError("A second chunk should never be read")

    @contextmanager
    def respond(*_args):
        try:
            yield SimpleNamespace(status=200, headers={}, stream=chunks)
        finally:
            closed.append(True)

    monkeypatch.setattr("src.tools.web._public_response", respond)
    with pytest.raises(ValueError, match="Response exceeded"):
        fetch_public_page("https://first.example", {})
    assert closed
