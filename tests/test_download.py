import hashlib
import zipfile

import pytest

from creditrisk.config import DataConfig
from creditrisk.data.download import (
    RAW_XLS_NAME,
    ChecksumMismatchError,
    download_dataset,
    extract_xls,
    sha256_of,
    verify_checksum,
)


def test_sha256_matches_hashlib(tmp_path):
    path = tmp_path / "blob.bin"
    payload = b"x" * 200_000
    path.write_bytes(payload)
    assert sha256_of(path) == hashlib.sha256(payload).hexdigest()


def test_verify_checksum_mismatch(tmp_path):
    path = tmp_path / "blob.bin"
    path.write_bytes(b"abc")
    with pytest.raises(ChecksumMismatchError):
        verify_checksum(path, "0" * 64)


def test_verify_checksum_is_case_insensitive(tmp_path):
    path = tmp_path / "blob.bin"
    path.write_bytes(b"abc")
    verify_checksum(path, sha256_of(path).upper())


def test_verify_checksum_none_skips(tmp_path):
    path = tmp_path / "blob.bin"
    path.write_bytes(b"abc")
    verify_checksum(path, None)


def test_extract_xls_flattens_member_path(tmp_path):
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../nested/data.xls", b"xls-bytes")
        zf.writestr("readme.txt", b"ignore me")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    target = extract_xls(archive, out_dir)
    assert target == out_dir / "data.xls"
    assert target.read_bytes() == b"xls-bytes"


def test_extract_xls_requires_single_member(tmp_path):
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("a.xls", b"1")
        zf.writestr("b.xls", b"2")
    with pytest.raises(ValueError, match="exactly one"):
        extract_xls(archive, tmp_path)


def test_download_skips_when_present(tmp_path, monkeypatch):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    existing = raw_dir / RAW_XLS_NAME
    existing.write_bytes(b"cached")

    def _fail(*_args, **_kwargs):
        raise AssertionError("network should not be touched")

    monkeypatch.setattr("urllib.request.urlopen", _fail)
    assert download_dataset(DataConfig(raw_dir=str(raw_dir))) == existing
