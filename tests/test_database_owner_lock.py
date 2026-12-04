"""Cross-process advisory ownership of the database file.

WAL coordinates SQLite readers and writers. It does not stop an external
process from copying, renaming or replacing the database file while a live
connection still holds it — the live process then flushes through a descriptor
whose inode is no longer the one at the path, which is how page 0 lost its
SQLite header and became a duplicate of an ordinary B-tree page.

These tests pin the contract: a store holds a SHARED lock for its lifetime, a
destructive operation takes the EXCLUSIVE lock and is refused while any owner
is alive, and both release cleanly.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from hermes_lcm.sqlite_util import (
    DatabaseOwnedByAnotherProcess,
    _locking_supported,
    database_is_owned,
    exclusive_database_access,
    hold_database_owned,
    owner_lock_path,
    release_database_owned,
)

pytestmark = pytest.mark.skipif(
    not _locking_supported(), reason="POSIX advisory locks unavailable"
)


@pytest.fixture()
def private_dir(tmp_path: Path) -> Path:
    """A directory SQLite accepts as a private artifact parent."""
    target = tmp_path / "private"
    target.mkdir(mode=0o700)
    return target


def _db(private_dir: Path, name: str = "lcm.db") -> Path:
    path = private_dir / name
    if not path.exists():
        sqlite = __import__("sqlite3")
        conn = sqlite.connect(path)
        conn.execute("CREATE TABLE t (x)")
        conn.commit()
        conn.close()
    return path


def test_owner_lock_path_is_a_sidecar(private_dir: Path) -> None:
    db = private_dir / "lcm.db"
    assert owner_lock_path(db) == private_dir / "lcm.db.owner-lock"


def test_no_owner_when_nothing_holds_the_lock(private_dir: Path) -> None:
    assert database_is_owned(_db(private_dir)) is False


def test_shared_holder_marks_database_owned(private_dir: Path) -> None:
    db = _db(private_dir)
    fd = hold_database_owned(db)
    try:
        assert database_is_owned(db) is True
    finally:
        release_database_owned(fd)
    assert database_is_owned(db) is False


def test_exclusive_access_is_refused_while_owned(private_dir: Path) -> None:
    db = _db(private_dir)
    fd = hold_database_owned(db)
    try:
        with pytest.raises(DatabaseOwnedByAnotherProcess) as excinfo:
            with exclusive_database_access(db):
                pass
        assert "owned by a running process" in str(excinfo.value)
    finally:
        release_database_owned(fd)


def test_exclusive_access_is_granted_once_released(private_dir: Path) -> None:
    db = _db(private_dir)
    fd = hold_database_owned(db)
    release_database_owned(fd)
    with exclusive_database_access(db):
        assert database_is_owned(db) is True
    assert database_is_owned(db) is False


def test_two_shared_holders_coexist(private_dir: Path) -> None:
    """Several stores (gateway + CLI + sub-agent) all hold the file."""
    db = _db(private_dir)
    first = hold_database_owned(db)
    second = hold_database_owned(db)
    try:
        assert database_is_owned(db) is True
    finally:
        release_database_owned(first)
        # Still owned by the second holder.
        assert database_is_owned(db) is True
        release_database_owned(second)
    assert database_is_owned(db) is False


def test_exclusive_then_second_exclusive_is_refused(private_dir: Path) -> None:
    db = _db(private_dir)
    with exclusive_database_access(db):
        with pytest.raises(DatabaseOwnedByAnotherProcess):
            with exclusive_database_access(db):
                pass


def _child(script: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(script)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        # The package imports as ``hermes-lcm`` from its own parent directory.
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parent.parent),
        },
    )


def test_lock_blocks_a_separate_process(private_dir: Path) -> None:
    """A different process sees the owner and is refused, not a thread only."""
    db = _db(private_dir)
    child = _child(
        f"""
        import importlib.util, sys, time
        from pathlib import Path
        root = Path({str(Path(__file__).resolve().parent.parent)!r})
        spec = importlib.util.spec_from_file_location(
            "hermes_lcm_util", root / "sqlite_util.py"
        )
        util = importlib.util.module_from_spec(spec)
        sys.modules["hermes_lcm_util"] = util
        spec.loader.exec_module(util)
        fd = util.hold_database_owned(Path({str(db)!r}))
        print("held", flush=True)
        time.sleep(2.0)
        """
    )
    try:
        assert child.stdout is not None
        line = child.stdout.readline().strip()
        assert line == "held"
        with pytest.raises(DatabaseOwnedByAnotherProcess):
            with exclusive_database_access(db):
                pass
    finally:
        child.wait(timeout=30)


def test_destroyed_header_check_and_lock_are_independent(private_dir: Path) -> None:
    """The header guard must not depend on the ownership lock being held."""
    from hermes_lcm.db_bootstrap import database_header_is_valid

    db = _db(private_dir)
    assert database_is_owned(db) is False
    assert database_header_is_valid(db) is True
    fd = hold_database_owned(db)
    try:
        assert database_header_is_valid(db) is True
    finally:
        release_database_owned(fd)
