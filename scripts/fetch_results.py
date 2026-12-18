#!/usr/bin/env python3
"""Fetch the EMR-HyperNEAT experiment-result data release.

This repository ships code only. The experiment result data (the JSON outputs the
analysis and figure scripts read) is distributed as a separate archive on Zenodo.
This script resolves the **latest** version from the Zenodo concept DOI, downloads
that archive, verifies its checksum against what Zenodo publishes, and unpacks it
into each paper's ``results/`` (and ``data/``) directory in place. New data releases
(additional papers under the same code) are picked up automatically, with no edit to
this script. When Zenodo answers a request with HTTP 429 (Too Many Requests), 500, 502,
503 or 504, which it does while busy, the script tries that request again after 2, 4,
8 and 16 seconds.

Usage
-----
    python scripts/fetch_results.py                          # download latest + verify + unpack
    python scripts/fetch_results.py --archive <path.tar.gz>  # use a local copy (offline)
    python scripts/fetch_results.py --check                  # verify an already-downloaded archive
    python scripts/fetch_results.py --keep                   # keep the downloaded archive

After it runs, e.g.:
    papers/emr-dynamic-functions/results/...
    papers/emr-neuromodulation/results/...
    papers/emr-hyperneat/data/...
are populated, and the paper analysis/figure scripts run without re-running experiments.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import shutil
import ssl
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import IO

# Data release coordinates
# The result data is archived on Zenodo. This is the *concept* DOI: it always
# resolves to the latest version, so new data releases are fetched automatically.
# The download URL and checksum for the current version are read from Zenodo at
# run time (see _resolve_latest), not hardcoded here.
ZENODO_CONCEPT_DOI = "10.5281/zenodo.21383893"
_ZENODO_CONCEPT_RECORD = "21383893"
_ZENODO_API = f"https://zenodo.org/api/records/{_ZENODO_CONCEPT_RECORD}"

# Zenodo answers some requests with HTTP 429 (Too Many Requests), 500, 502, 503 or 504 while
# it is busy, and such answers often pass within seconds, so a request is tried again after
# each wait.
_RETRY_CODES = frozenset({429, 500, 502, 503, 504})
_RETRY_WAITS_S = (2, 4, 8, 16)
_TIMEOUT_S = 60  # per connection and per read: a stalled transfer fails instead of hanging
_sleep = time.sleep  # the tests replace it, to try again without waiting
# What a request or a transfer raises when the network or Zenodo fails, as against a local
# file's error (http.client.IncompleteRead: a chunked transfer that broke; ssl.SSLError: a TLS
# failure after the handshake, which urlopen does not wrap)
_NETWORK_ERRORS = (urllib.error.URLError, http.client.HTTPException, ssl.SSLError, TimeoutError,
                   ConnectionError)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _open(url: str) -> IO[bytes]:
    """Open ``url``, trying again after each wait in ``_RETRY_WAITS_S`` while Zenodo answers
    with an HTTP code in ``_RETRY_CODES``.

    Raises:
        urllib.error.URLError: The last attempt's HTTP error once the waits are spent, or at
            once another HTTP code, no network or a timeout while connecting.
        TimeoutError, ConnectionError, http.client.HTTPException, ssl.SSLError: No answer, a
            broken connection, a malformed answer or a TLS failure while waiting for the
            response; not tried again.
    """
    for wait in _RETRY_WAITS_S:
        try:
            return urllib.request.urlopen(url, timeout=_TIMEOUT_S)  # noqa: S310 (Zenodo URL)
        except urllib.error.HTTPError as e:
            if e.code not in _RETRY_CODES:
                raise
            e.close()
            print(f"  Zenodo answered HTTP {e.code} ({e.reason}); trying again in {wait} s")
        _sleep(wait)
    return urllib.request.urlopen(url, timeout=_TIMEOUT_S)  # noqa: S310 (Zenodo URL)


def _download(url: str, dest: Path) -> None:
    """Write the file at ``url`` to ``dest``, with `_open`'s retries.

    The bytes go to ``dest`` with ``.part`` appended, which becomes ``dest`` once the transfer
    has its full length, so a failed transfer leaves no partial file and keeps an earlier
    ``dest`` (an archive kept by ``--keep``).

    Raises:
        urllib.error.ContentTooShortError: The transfer ended before its Content-Length, which
            reading the response does not report.
    """
    part = dest.with_name(dest.name + ".part")
    try:
        with _open(url) as resp, open(part, "wb") as out:
            shutil.copyfileobj(resp, out, 1 << 20)
            length = resp.headers.get("Content-Length")
            if length is not None and out.tell() < int(length):
                raise urllib.error.ContentTooShortError(
                    f"the transfer ended after {out.tell()} of {length} bytes", None)
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)


def _unreachable(url: str, error: Exception) -> str:
    """The message for a request that still fails after `_open`'s retries."""
    return (
        f"Could not reach Zenodo ({url}): {error}\n"
        f"Zenodo outages are usually brief; retry, or download the archive by hand from\n"
        f"  https://doi.org/{ZENODO_CONCEPT_DOI}\n"
        f"and unpack it with:  python scripts/fetch_results.py --archive <path-to-archive.tar.gz>"
    )


def _resolve_latest() -> tuple[str, str, str, str]:
    """Query Zenodo for the latest version.

    Returns ``(download_url, md5, filename, version_doi)`` for the latest release's
    ``.tar.gz`` archive. Requesting the concept record returns the newest version.
    """
    with _open(_ZENODO_API) as resp:
        meta = json.load(resp)
    archives = [f for f in meta.get("files", []) if f["key"].endswith(".tar.gz")]
    if not archives:
        raise SystemExit(f"No .tar.gz archive found on the Zenodo record ({_ZENODO_API}).")
    f = archives[0]
    return f["links"]["self"], f["checksum"].split(":", 1)[1], f["key"], meta.get("doi", "?")


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify(path: Path, expected_md5: str) -> None:
    digest = _md5(path)
    if digest != expected_md5:
        raise SystemExit(
            f"Checksum mismatch for {path.name}:\n  expected md5 {expected_md5}\n  got md5      {digest}"
        )
    print(f"  checksum OK (md5 {digest[:16]}...)")


def _unpack(archive: Path) -> None:
    print(f"Unpacking into {REPO_ROOT}")
    with tarfile.open(archive, "r:gz") as tar:
        members = [m for m in tar.getmembers() if m.name.startswith("papers/")]
        # guard against path traversal
        for m in members:
            target = (REPO_ROOT / m.name).resolve()
            if not str(target).startswith(str(REPO_ROOT)):
                raise SystemExit(f"Refusing to extract outside the repo: {m.name}")
        try:
            tar.extractall(REPO_ROOT, members=members, filter="data")
        except TypeError:  # filter= added in Python 3.12
            tar.extractall(REPO_ROOT, members=members)
    print(f"  unpacked {len(members)} entries")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="verify a downloaded archive, do not unpack")
    ap.add_argument("--keep", action="store_true", help="keep the downloaded archive")
    ap.add_argument("--archive", type=Path, default=None, help="path to a local archive (offline)")
    args = ap.parse_args()

    # Local archive: verify against the latest published checksum if Zenodo is reachable,
    # otherwise unpack it unverified (offline use).
    if args.archive:
        print(f"Using local archive {args.archive}")
        try:
            _, md5, _, doi = _resolve_latest()
            print(f"  latest release: DOI {doi}")
            _verify(args.archive, md5)
        except _NETWORK_ERRORS:
            print("  warning: could not reach Zenodo for the checksum; unpacking unverified")
        _unpack(args.archive)
        return

    try:
        url, md5, name, doi = _resolve_latest()
    except _NETWORK_ERRORS as e:
        raise SystemExit(_unreachable(_ZENODO_API, e))
    print(f"EMR-HyperNEAT data release (latest: {name}, DOI {doi}, concept {ZENODO_CONCEPT_DOI})")
    tmp = Path(tempfile.gettempdir()) / name

    if args.check:
        if not tmp.exists():
            raise SystemExit(f"No local archive at {tmp}; run without --check first.")
        _verify(tmp, md5)
        return

    print(f"Downloading {url}")
    try:
        _download(url, tmp)
    except _NETWORK_ERRORS as e:
        raise SystemExit(_unreachable(url, e))
    print("Verifying checksum...")
    _verify(tmp, md5)
    _unpack(tmp)
    if not args.keep:
        tmp.unlink(missing_ok=True)
    print("Done. Each paper's results/ (and data/) are now populated.")


if __name__ == "__main__":
    sys.exit(main())
