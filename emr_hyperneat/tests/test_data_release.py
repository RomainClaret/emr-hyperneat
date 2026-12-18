"""Tests for the Zenodo data-release fetch (``scripts/fetch_results.py``).

Two layers:

1. Offline / hermetic tests that exercise the script's parse, verify, and unpack
   logic with a mocked Zenodo response and small in-memory archives. These run
   everywhere, including CI, with no network.
2. Live ``network``-marked tests that confirm the real Zenodo record resolves and
   serves the archive, through the script's retries. They skip when Zenodo cannot be
   reached or is still busy once the retries are spent, so an offline machine or an
   outage skips; any other answer, such as a record moved or removed, fails.
"""
from __future__ import annotations

import hashlib
import http.client
import importlib.util
import io
import json
import ssl
import sys
import tarfile
import types
import urllib.error
import urllib.request
from pathlib import Path

import pytest

# fetch_results.py lives in scripts/, which is excluded from the installed package,
# so load it directly by path.
_FR_PATH = Path(__file__).resolve().parents[2] / "scripts" / "fetch_results.py"
_spec = importlib.util.spec_from_file_location("fetch_results", _FR_PATH)
fr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fr)


# Offline: parsing the Zenodo response

_FAKE_ZENODO = {
    "doi": "10.5281/zenodo.21383894",
    "files": [
        {"key": "README.md", "checksum": "md5:" + "0" * 32, "links": {"self": "https://x/readme"}},
        {
            "key": "emr-hyperneat-data-v0.1.0.tar.gz",
            "checksum": "md5:f019e9691356535954ccb09919e1be9a",
            "links": {
                "self": "https://zenodo.org/api/records/21383894/files/"
                "emr-hyperneat-data-v0.1.0.tar.gz/content"
            },
        },
    ],
}


def test_resolve_latest_parses_zenodo_json(monkeypatch):
    """_resolve_latest picks the .tar.gz and returns (url, md5, name, doi)."""
    payload = json.dumps(_FAKE_ZENODO).encode()
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: io.BytesIO(payload))

    url, md5, name, doi = fr._resolve_latest()

    assert name == "emr-hyperneat-data-v0.1.0.tar.gz"  # the .tar.gz, not README.md
    assert md5 == "f019e9691356535954ccb09919e1be9a"  # the "md5:" prefix is stripped
    assert url.endswith(".tar.gz/content")
    assert doi == "10.5281/zenodo.21383894"


def test_resolve_latest_errors_without_archive(monkeypatch):
    """A record with no .tar.gz is a clear failure, not a silent wrong result."""
    payload = json.dumps({"doi": "x", "files": [{"key": "notes.txt", "checksum": "md5:0",
                                                 "links": {"self": "u"}}]}).encode()
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: io.BytesIO(payload))
    with pytest.raises(SystemExit):
        fr._resolve_latest()


# Offline: Zenodo's busy answers are tried again

def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://zenodo.org/x", code, "reason", None, io.BytesIO())


class _Response(io.BytesIO):
    """A response as the fetcher reads it: a body, its Content-Length unless ``length`` is
    None, and ``breaks`` raised after the body (a chunked transfer or a TLS session that broke).
    """

    def __init__(self, body: bytes, length: int | None = None,
                 breaks: BaseException | None = None):
        super().__init__(body)
        self.headers = {} if length is None else {"Content-Length": str(length)}
        self.breaks = breaks

    def read(self, size: int | None = -1) -> bytes:
        chunk = super().read(size)
        if self.breaks is not None and not chunk:
            raise self.breaks
        return chunk


def _answers(monkeypatch, *answers) -> list:
    """Make urlopen raise or return each of ``answers`` in turn (bytes: a complete response);
    return its calls."""
    calls, pending = [], list(answers)

    def fake_urlopen(url, timeout=None):
        calls.append((url, timeout))
        answer = pending.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return _Response(answer, len(answer)) if isinstance(answer, bytes) else answer

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return calls


def test_open_tries_a_busy_answer_again(monkeypatch):
    """An HTTP 429 or 5xx answer is tried again after the first waits, each with the timeout."""
    waits = []
    monkeypatch.setattr(fr, "_sleep", waits.append)
    calls = _answers(monkeypatch, _http_error(429), _http_error(503), b"payload")

    with fr._open("https://zenodo.org/x") as resp:
        assert resp.read() == b"payload"
    assert waits == [2, 4]
    assert [timeout for _, timeout in calls] == [fr._TIMEOUT_S] * 3


def test_open_gives_up_after_the_last_wait(monkeypatch):
    waits = []
    monkeypatch.setattr(fr, "_sleep", waits.append)
    calls = _answers(monkeypatch, *[_http_error(429) for _ in range(5)])

    with pytest.raises(urllib.error.HTTPError) as info:
        fr._open("https://zenodo.org/x")
    assert info.value.code == 429
    assert waits == [2, 4, 8, 16] and len(calls) == 5


@pytest.mark.parametrize("error", [_http_error(404), urllib.error.URLError("no network")],
                         ids=["http_404", "no_network"])
def test_open_raises_another_error_at_once(monkeypatch, error):
    """An error that another attempt would not change raises without a wait."""
    waits = []
    monkeypatch.setattr(fr, "_sleep", waits.append)
    calls = _answers(monkeypatch, error)

    with pytest.raises(urllib.error.URLError):
        fr._open("https://zenodo.org/x")
    assert waits == [] and len(calls) == 1


def test_download_writes_the_archive_after_a_busy_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(fr, "_sleep", lambda seconds: None)
    _answers(monkeypatch, _http_error(502), b"archive bytes")
    dest = tmp_path / "a.tar.gz"

    fr._download("https://zenodo.org/a.tar.gz", dest)

    assert dest.read_bytes() == b"archive bytes"
    assert not (tmp_path / "a.tar.gz.part").exists()


def test_download_refuses_a_short_transfer(tmp_path, monkeypatch):
    """A transfer that ends before its Content-Length raises and leaves nothing."""
    _answers(monkeypatch, _Response(b"x" * 50, length=100))
    dest = tmp_path / "a.tar.gz"

    with pytest.raises(urllib.error.ContentTooShortError):
        fr._download("https://zenodo.org/a.tar.gz", dest)
    assert not dest.exists() and not (tmp_path / "a.tar.gz.part").exists()


@pytest.mark.parametrize("answer", [urllib.error.URLError("busy"), _Response(b"x" * 50, length=100),
                                    _Response(b"x" * 50, breaks=http.client.IncompleteRead(b"")),
                                    _Response(b"x" * 50, breaks=ssl.SSLError("bad record mac"))],
                         ids=["no_answer", "short_transfer", "broken_chunk", "tls_error"])
def test_a_failed_download_stops_with_the_advice_and_keeps_an_archive(tmp_path, monkeypatch,
                                                                      answer):
    """A download that fails says how to fetch the archive by hand, leaves no partial file
    and keeps the archive an earlier ``--keep`` run left."""
    latest = ("https://zenodo.org/a.tar.gz", "0" * 32, "a.tar.gz", "10.5281/zenodo.1")
    monkeypatch.setattr(fr, "_resolve_latest", lambda: latest)
    monkeypatch.setattr(fr, "tempfile", types.SimpleNamespace(gettempdir=lambda: str(tmp_path)))
    monkeypatch.setattr(sys, "argv", ["fetch_results.py"])
    _answers(monkeypatch, answer)
    kept = tmp_path / "a.tar.gz"
    kept.write_bytes(b"kept")

    with pytest.raises(SystemExit) as info:
        fr.main()
    assert "--archive" in str(info.value)
    assert kept.read_bytes() == b"kept"
    assert not (tmp_path / "a.tar.gz.part").exists()


# Offline: when the live tests skip

def _skip_if_unreachable(error: BaseException, what: str) -> None:
    """Skip when ``error`` says Zenodo cannot be reached or is still busy after the fetcher's
    retries; raise any other HTTP answer, such as a record moved or removed (404), which a
    user would meet too."""
    if isinstance(error, urllib.error.HTTPError) and error.code not in fr._RETRY_CODES:
        raise error
    pytest.skip(f"{what}: {error}")


@pytest.mark.parametrize("error", [urllib.error.URLError("no network"), _http_error(429),
                                   _http_error(503), TimeoutError("timed out"),
                                   http.client.IncompleteRead(b""), ssl.SSLError("bad record mac")],
                         ids=["no_network", "http_429", "http_503", "timeout", "broken_chunk",
                              "tls_error"])
def test_the_live_tests_skip_when_zenodo_cannot_be_reached(error):
    assert isinstance(error, fr._NETWORK_ERRORS)  # what the live tests catch
    with pytest.raises(pytest.skip.Exception):
        _skip_if_unreachable(error, "Zenodo unreachable")


def test_the_live_tests_fail_on_another_answer():
    """A record moved or removed fails the live tests instead of skipping them."""
    with pytest.raises(urllib.error.HTTPError):
        _skip_if_unreachable(_http_error(404), "Zenodo unreachable")


# Offline: checksum verification

def test_verify_accepts_and_rejects_md5(tmp_path):
    f = tmp_path / "blob.bin"
    f.write_bytes(b"hello data release")
    good = hashlib.md5(f.read_bytes()).hexdigest()

    fr._verify(f, good)  # matching md5: no error
    with pytest.raises(SystemExit):
        fr._verify(f, "0" * 32)  # wrong md5


# Offline: unpack only papers/ + block path traversal

def _make_targz(dest: Path, members: dict[str, bytes]) -> Path:
    with tarfile.open(dest, "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return dest


def test_unpack_extracts_only_papers_members(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(fr, "REPO_ROOT", root)
    archive = _make_targz(
        tmp_path / "a.tar.gz",
        {"papers/emr-x/results/r.json": b"{}", "outside.txt": b"nope"},
    )

    fr._unpack(archive)

    assert (root / "papers/emr-x/results/r.json").exists()
    assert not (root / "outside.txt").exists()  # non-papers/ members are skipped


def test_unpack_blocks_path_traversal(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(fr, "REPO_ROOT", root)
    archive = _make_targz(tmp_path / "evil.tar.gz", {"papers/../../evil.json": b"x"})

    with pytest.raises(SystemExit):  # target resolves outside REPO_ROOT
        fr._unpack(archive)
    assert not (tmp_path / "evil.json").exists()


# Live: Zenodo is actually reachable and serving the archive

@pytest.mark.network
def test_zenodo_live_resolves_and_reachable():
    """The real concept record resolves to a well-formed, downloadable archive."""
    try:
        url, md5, name, doi = fr._resolve_latest()
    except fr._NETWORK_ERRORS as e:
        _skip_if_unreachable(e, "Zenodo unreachable")

    assert "zenodo.org" in url
    assert len(md5) == 32 and all(c in "0123456789abcdef" for c in md5)
    assert name.endswith(".tar.gz")
    assert doi.startswith("10.5281/zenodo.")

    try:  # confirm Zenodo serves the file, without pulling the whole ~9.5 MB
        with fr._open(url) as resp:
            head = resp.read(8192)
    except fr._NETWORK_ERRORS as e:
        _skip_if_unreachable(e, "Zenodo archive unreachable")
    assert head, "archive URL returned no data"


@pytest.mark.network
@pytest.mark.slow
def test_zenodo_archive_downloads_and_md5_matches(tmp_path):
    """End-to-end: the full archive downloads and its md5 matches Zenodo's."""
    try:
        url, md5, name, _ = fr._resolve_latest()
        dest = tmp_path / name
        fr._download(url, dest)
    except fr._NETWORK_ERRORS as e:
        _skip_if_unreachable(e, "Zenodo unreachable")
    fr._verify(dest, md5)  # raises SystemExit on mismatch
