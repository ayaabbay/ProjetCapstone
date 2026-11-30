"""Exercise retrying partial official archive responses without accessing the network."""

from types import SimpleNamespace

import pytest

from scripts import mini_archive_inventory as source


def response(start, end, body, code, etag=source.ETAG):
    head = f"HTTP/2 206\r\nContent-Range: bytes {start}-{end}/{source.SIZE}\r\nETag: {etag}\r\n\r\n"
    return SimpleNamespace(returncode=code, stdout=head.encode()+body, stderr=b"")


def test_range_resume_preserves_authenticated_prefix(monkeypatch):
    calls = []

    def run(cmd, **kwargs):
        requested = cmd[cmd.index("--range")+1]
        calls.append(requested)
        if len(calls)==1:
            return response(100,104,b"abc",28)
        return response(103,104,b"de",0)

    monkeypatch.setattr(source.subprocess,"run",run)
    assert source.ZipRanges().fetch(100,105)==b"abcde"
    assert calls==["100-104","103-104"]


def test_range_rejects_archive_identity_change(monkeypatch):
    monkeypatch.setattr(source.subprocess,"run",
                        lambda *args,**kwargs:response(100,104,b"abcde",0,etag='"different"'))
    with pytest.raises(OSError,match="identity"):
        source.ZipRanges().fetch(100,105)
