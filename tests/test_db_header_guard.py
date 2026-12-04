"""Guard: refuse an on-disk lcm.db whose SQLite header is gone.

The failure this covers: page 0 of the database file loses the 100-byte
``SQLite format 3\0`` header and starts with a regular B-tree page type
instead. ``sqlite3.connect()`` does not report that on open — the file looks
openable until the first statement — and SQLite will happily create a WAL
beside a body that is no longer a database. Checking the magic before the
handle is opened turns silent corruption into an immediate, actionable error.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from hermes_lcm.db_bootstrap import (
    LcmDatabaseHeaderCorrupt,
    database_header_is_valid,
    refuse_corrupt_database_header,
)

HEADER = b"SQLite format 3\x00"


def _make_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE messages (store_id INTEGER PRIMARY KEY, content TEXT)")
    conn.execute("INSERT INTO messages (content) VALUES ('hello')")
    conn.commit()
    conn.close()


def _destroy_header(path: Path) -> None:
    """Simulate the observed corruption: page 0 becomes a plain table page."""
    data = bytearray(path.read_bytes())
    data[0] = 0x0D  # leaf table b-tree page, as seen in the damaged file
    path.write_bytes(bytes(data))


def test_real_database_header_is_valid(tmp_path: Path) -> None:
    db = tmp_path / "lcm.db"
    _make_db(db)
    assert database_header_is_valid(db) is True
    refuse_corrupt_database_header(db)  # must not raise


def test_header_is_valid_reads_first_sixteen_bytes(tmp_path: Path) -> None:
    db = tmp_path / "lcm.db"
    db.write_bytes(HEADER + b"\x00" * 4080)
    assert database_header_is_valid(db) is True


def test_missing_file_is_treated_as_fresh_database(tmp_path: Path) -> None:
    assert database_header_is_valid(tmp_path / "not-created-yet.db") is True


def test_empty_file_is_treated_as_fresh_database(tmp_path: Path) -> None:
    db = tmp_path / "empty.db"
    db.write_bytes(b"")
    assert database_header_is_valid(db) is True


def test_short_file_is_treated_as_fresh_database(tmp_path: Path) -> None:
    db = tmp_path / "short.db"
    db.write_bytes(b"SQLite")
    assert database_header_is_valid(db) is True


def test_destroyed_header_is_refused(tmp_path: Path) -> None:
    db = tmp_path / "lcm.db"
    _make_db(db)
    _destroy_header(db)
    assert database_header_is_valid(db) is False
    with pytest.raises(LcmDatabaseHeaderCorrupt) as excinfo:
        refuse_corrupt_database_header(db)
    message = str(excinfo.value)
    assert "SQLite header missing" in message
    assert "restore" in message.lower()


def test_destroyed_header_leaves_file_untouched(tmp_path: Path) -> None:
    db = tmp_path / "lcm.db"
    _make_db(db)
    _destroy_header(db)
    before = db.read_bytes()
    with pytest.raises(LcmDatabaseHeaderCorrupt):
        refuse_corrupt_database_header(db)
    assert db.read_bytes() == before
    # A WAL must not be created next to a body that is not a database.
    assert not (tmp_path / "lcm.db-wal").exists()


def test_overwritten_with_foreign_bytes_is_refused(tmp_path: Path) -> None:
    """External bytes landing in page 0 also strip the magic."""
    db = tmp_path / "lcm.db"
    _make_db(db)
    data = bytearray(db.read_bytes())
    data[0:28] = b"\x16\x03\x01\x02\x00" + b"\xAB" * 23  # TLS record header shape
    db.write_bytes(bytes(data))
    assert database_header_is_valid(db) is False
    with pytest.raises(LcmDatabaseHeaderCorrupt):
        refuse_corrupt_database_header(db)
