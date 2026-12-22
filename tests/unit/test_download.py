import hashlib

import pytest

from engine.data.download import HashMismatchError, fetch_file, verify


def test_a_changed_file_is_refused(tmp_path):
    path = tmp_path / "data.csv"
    path.write_bytes(b"original")
    good = hashlib.sha256(b"original").hexdigest()
    verify(path, good)
    path.write_bytes(b"changed")
    with pytest.raises(HashMismatchError):
        verify(path, good)


def test_an_existing_file_is_checked_again_and_not_downloaded(tmp_path):
    path = tmp_path / "data.csv"
    path.write_bytes(b"changed")
    with pytest.raises(HashMismatchError):
        fetch_file("https://invalid.test/data.csv", path, "0" * 64)
