"""SQLite lock-contention helpers shared by the LCM engine.

Isolated from ``engine.py`` (WS5 seam): lock-contention detection, bounded
``busy_timeout`` changes, and transaction-preserving savepoints are pure SQLite
concerns with no engine state. Callers keep their own policy constants (for
example the session-end timeout budget).
"""

from __future__ import annotations

import errno
import os
from pathlib import Path
import sqlite3
import stat
import threading
import uuid
from contextlib import contextmanager
from typing import Iterator, List

try:  # POSIX advisory locks; absent on Windows, where callers degrade to no-op.
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]


_SQLITE_SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")


def _sqlite_artifact_error(path: Path, reason: str) -> OSError:
    return OSError(errno.EPERM, f"refusing SQLite artifact {path.name!r}: {reason}", str(path))


def _same_file_identity(left: os.stat_result, right: os.stat_result) -> bool:
    return (left.st_dev, left.st_ino) == (right.st_dev, right.st_ino)


def _validate_sqlite_artifact(path: Path, file_stat: os.stat_result) -> None:
    if not stat.S_ISREG(file_stat.st_mode):
        raise _sqlite_artifact_error(path, "not a regular file")
    if file_stat.st_nlink != 1:
        raise _sqlite_artifact_error(path, "link count is not one")


def _require_sqlite_artifact_absent(path: Path, *, directory_fd: int) -> None:
    """Accept a vanished sidecar only while its directory entry stays absent."""
    try:
        current = os.stat(path.name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    _validate_sqlite_artifact(path, current)
    raise _sqlite_artifact_error(path, "directory entry changed while opening")


def _open_private_sqlite_directory(path: Path) -> int:
    directory = path.parent
    expected = os.stat(directory, follow_symlinks=False)
    if not stat.S_ISDIR(expected.st_mode):
        raise _sqlite_artifact_error(path, "parent is not a regular directory")
    if expected.st_mode & 0o022:
        raise _sqlite_artifact_error(path, "parent directory is writable by another user")
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_BINARY", 0)
    directory_fd = os.open(directory, flags)
    opened = os.fstat(directory_fd)
    if not stat.S_ISDIR(opened.st_mode) or not _same_file_identity(expected, opened):
        os.close(directory_fd)
        raise _sqlite_artifact_error(path, "parent directory changed while opening")
    return directory_fd


def _chmod_sqlite_artifact_at(
    path: Path,
    *,
    directory_fd: int,
    create: bool,
    allow_sidecar_disappearance: bool = False,
) -> bool:
    expected: os.stat_result | None
    try:
        expected = os.stat(path.name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        if not create:
            return False
        expected = None
    if expected is not None:
        _validate_sqlite_artifact(path, expected)

    # Never open an EXISTING SQLite file read-write just to chmod it (#588, #660, #688). POSIX
    # releases every fcntl lock a process holds on a file when it closes ANY descriptor to
    # it, so an open/fchmod/close silently dropped the live connection's DB and WAL locks;
    # another process's last close then unlinked the WAL underneath it. So:
    #   - an already private (0600) file is left alone without being opened at all;
    #   - otherwise pin the inode with O_PATH (closing it does not touch locks on Linux)
    #     and chmod through /proc/self/fd;
    #   - with no such path, refuse rather than open and close the file.
    # New files (O_CREAT|O_EXCL) keep the read-write path.
    use_o_path = False
    if expected is not None:
        if stat.S_IMODE(expected.st_mode) == 0o600:
            return True
        use_o_path = hasattr(os, "O_PATH") and os.path.isdir("/proc/self/fd")
        if not use_o_path:
            raise _sqlite_artifact_error(
                path,
                f"permissions are {stat.S_IMODE(expected.st_mode):04o}; cannot tighten "
                "without dropping SQLite locks on this platform; "
                f"chmod 600 {path} manually",
            )
    if use_o_path:
        flags = os.O_PATH | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    else:
        flags = os.O_RDWR | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        flags |= getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    if expected is None:
        flags |= os.O_CREAT | os.O_EXCL
    try:
        fd = os.open(path.name, flags, 0o600, dir_fd=directory_fd)
    except FileExistsError:
        if expected is not None:
            raise
        return _chmod_sqlite_artifact_at(
            path,
            directory_fd=directory_fd,
            create=False,
        )
    except FileNotFoundError:
        if not allow_sidecar_disappearance:
            raise
        _require_sqlite_artifact_absent(path, directory_fd=directory_fd)
        return False
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode):
            raise _sqlite_artifact_error(path, "not a regular file")
        if expected is not None and not _same_file_identity(expected, opened):
            raise _sqlite_artifact_error(path, "directory entry changed while opening")
        if opened.st_nlink == 0 and allow_sidecar_disappearance:
            _require_sqlite_artifact_absent(path, directory_fd=directory_fd)
            return False
        _validate_sqlite_artifact(path, opened)
        if use_o_path:
            os.chmod(f"/proc/self/fd/{fd}", 0o600)
        else:
            os.fchmod(fd, 0o600)
        restricted = os.fstat(fd)
        if restricted.st_nlink == 0 and allow_sidecar_disappearance:
            _require_sqlite_artifact_absent(path, directory_fd=directory_fd)
            return False
        if restricted.st_nlink != 1:
            raise _sqlite_artifact_error(path, "link count changed while restricting permissions")
    finally:
        os.close(fd)
    return True


def _restrict_existing_sqlite_artifacts(db_path: Path) -> None:
    """Restrict verified, single-link SQLite files without following links."""
    if os.name != "posix":  # pragma: no cover - Windows compatibility fallback
        for artifact in (
            db_path,
            *(db_path.with_name(db_path.name + suffix) for suffix in _SQLITE_SIDECAR_SUFFIXES),
        ):
            try:
                artifact.chmod(0o600)
            except FileNotFoundError:
                continue
        return

    directory_fd = _open_private_sqlite_directory(db_path)
    try:
        _chmod_sqlite_artifact_at(
            db_path,
            directory_fd=directory_fd,
            create=False,
        )
        for suffix in _SQLITE_SIDECAR_SUFFIXES:
            _chmod_sqlite_artifact_at(
                db_path.with_name(db_path.name + suffix),
                directory_fd=directory_fd,
                create=False,
                allow_sidecar_disappearance=True,
            )
    finally:
        os.close(directory_fd)


def _prepare_private_sqlite_file(path: Path) -> None:
    """Create or tighten one SQLite file and its existing sidecars safely."""
    if os.name != "posix":  # pragma: no cover - Windows compatibility fallback
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0)
        fd = os.open(path, flags, 0o600)
        try:
            if hasattr(os, "fchmod"):
                os.fchmod(fd, 0o600)
            else:
                path.chmod(0o600)
        finally:
            os.close(fd)
        _restrict_existing_sqlite_artifacts(path)
        return

    directory_fd = _open_private_sqlite_directory(path)
    try:
        _chmod_sqlite_artifact_at(path, directory_fd=directory_fd, create=True)
        for suffix in _SQLITE_SIDECAR_SUFFIXES:
            _chmod_sqlite_artifact_at(
                path.with_name(path.name + suffix),
                directory_fd=directory_fd,
                create=False,
                allow_sidecar_disappearance=True,
            )
    finally:
        os.close(directory_fd)


# --------------------------------------------------------------------------- #
#  Global per-file write lock (single-writer serialization)
# --------------------------------------------------------------------------- #
#
# Every LCM store (MessageStore, SummaryDAG, LifecycleStateStore,
# AssertionStore, QueryViewStore, RollupStore, VectorStore, TrajectoryStore)
# points at the *same* physical database file but used to own its own
# ``threading.RLock``.  Because the locks were per-store, two stores in the
# same process could enter a write transaction on the same file at the same
# time -- Python-level serialization did not exist, and the only thing keeping
# writers apart was SQLite's own file lock, which is exactly the interleaving
# that produced the historical on-disk corruption.
#
# The registry below maps one resolved database path to ONE re-entrant lock.
# Every store that writes to that file acquires the same lock object, so all
# intra-process writes to one database are serialized by a single lock.  The
# lock is keyed by the *path*, not the inode, so a database file that is
# renamed/replaced (gateway restart, manual swap) keeps the same lock and no
# writer can slip in against a stale mapping.
#
# Cross-process serialization is still SQLite's job: WAL + ``busy_timeout`` +
# explicit ``BEGIN IMMEDIATE`` on every write transaction (see
# ``write_transaction`` below).

_write_locks_guard = threading.Lock()
_write_locks: dict[str, threading.RLock] = {}


def _canonical_db_key(db_path: object) -> str:
    """Return a stable registry key for ``db_path``.

    ``:memory:`` databases are private to their own connection, so they never
    share a lock and always get a fresh unique key.
    """
    text = str(db_path)
    if text == ":memory:" or text.startswith("file::memory:") or ":memory:" in text:
        return f"\x00memory:{uuid.uuid4().hex}"
    try:
        return str(Path(text).resolve())
    except Exception:  # pragma: no cover - defensive
        return str(Path(text).absolute())


def write_lock_for(db_path: object) -> threading.RLock:
    """Return the single process-wide write lock for ``db_path``.

    All stores bound to the same physical database file receive the *same*
    lock object, so their write transactions can never overlap in-process.
    """
    key = _canonical_db_key(db_path)
    with _write_locks_guard:
        lock = _write_locks.get(key)
        if lock is None:
            lock = threading.RLock()
            _write_locks[key] = lock
        return lock


def reset_write_locks() -> None:
    """Drop every registered write lock (test hygiene only)."""
    with _write_locks_guard:
        _write_locks.clear()


def _in_transaction(conn: sqlite3.Connection) -> bool:
    """Return True when ``conn`` is already inside an explicit transaction."""
    try:
        return bool(conn.in_transaction)
    except Exception:  # pragma: no cover - very old sqlite3
        return False


@contextmanager
def write_transaction(
    conn: sqlite3.Connection,
    db_path: object,
    *,
    immediate: bool = True,
) -> Iterator[None]:
    """Serialize one write transaction under the global per-file write lock.

    Acquires the shared lock for ``db_path``, then opens ``BEGIN IMMEDIATE``
    (unless the caller is already inside a transaction, in which case it joins
    the outer one) and commits on success / rolls back on failure.  Using
    ``BEGIN IMMEDIATE`` -- rather than a deferred transaction that upgrades on
    first write -- makes lock contention visible up front so the configured
    ``busy_timeout`` resolves it instead of failing mid-transaction.
    """
    lock = write_lock_for(db_path)
    with lock:
        began = False
        if immediate and not _in_transaction(conn):
            conn.execute("BEGIN IMMEDIATE")
            began = True
        try:
            yield
        except BaseException:
            if began:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    pass
            raise
        else:
            if began:
                conn.commit()


def _is_sqlite_locked_error(exc: BaseException) -> bool:
    """Return True when an exception chain represents SQLite lock contention."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        message = str(current).lower()
        if isinstance(current, sqlite3.Error) and "locked" in message:
            return True
        current = current.__cause__ or current.__context__
    return False


def _sqlite_busy_timeout_ms(conn: sqlite3.Connection) -> int:
    row = conn.execute("PRAGMA busy_timeout").fetchone()
    return int(row[0]) if row and row[0] is not None else 0


@contextmanager
def _sqlite_savepoint(conn: sqlite3.Connection) -> Iterator[None]:
    """Isolate helper writes without taking ownership of a caller transaction."""
    # UUID hex contains only identifier-safe characters and keeps every nested
    # helper's SAVEPOINT name unique with a fixed upper bound on name length.
    name = f"lcm_{uuid.uuid4().hex}"
    conn.execute(f"SAVEPOINT {name}")
    try:
        yield
    except BaseException:
        try:
            conn.execute(f"ROLLBACK TO SAVEPOINT {name}")
        finally:
            conn.execute(f"RELEASE SAVEPOINT {name}")
        raise
    else:
        conn.execute(f"RELEASE SAVEPOINT {name}")


@contextmanager
def _temporary_sqlite_busy_timeout(
    connections: List[sqlite3.Connection | None],
    timeout_ms: int,
) -> Iterator[None]:
    """Temporarily bound SQLite lock waits for gateway-critical paths."""
    bounded_timeout = max(0, int(timeout_ms))
    originals: list[tuple[sqlite3.Connection, int]] = []
    for conn in connections:
        if conn is None:
            continue
        original = _sqlite_busy_timeout_ms(conn)
        conn.execute(f"PRAGMA busy_timeout={bounded_timeout}")
        originals.append((conn, original))
    try:
        yield
    finally:
        for conn, original in reversed(originals):
            conn.execute(f"PRAGMA busy_timeout={original}")


# ── Cross-process advisory ownership of the database file ────────────────────
#
# WAL only coordinates *SQLite* readers and writers. It gives no protection
# against an external process that copies, renames or replaces the database
# file while a live connection still holds it: the process can then flush
# through a file descriptor whose inode is no longer the one at the path, which
# is how page 0 lost its SQLite header and became a duplicate of an ordinary
# B-tree page (displaced header, conversation payload inside the file body).
#
# These helpers put a POSIX advisory lock on a sidecar ``<db>.owner-lock`` file,
# kept separate from the database so it survives a replace of the database
# itself. A writer (the store) holds a SHARED lock for its whole lifetime;
# destructive operations (backup, restore, replace) must take the EXCLUSIVE
# lock, which fails immediately while any writer is alive. flock is advisory:
# only cooperating code observes it, and that is exactly the contract here.
_OWNER_LOCK_SUFFIX = ".owner-lock"


def owner_lock_path(db_path: object) -> Path:
    """Return the sidecar path holding the cross-process ownership lock."""
    path = Path(os.fspath(db_path))
    return path.with_name(path.name + _OWNER_LOCK_SUFFIX)


class DatabaseOwnedByAnotherProcess(RuntimeError):
    """Raised when a destructive operation targets a live database.

    The database is currently owned by a running process (the gateway, a CLI
    session or a sub-agent). Copying, renaming or replacing it now would let
    that process keep writing through its old descriptor, which corrupts the
    file. Stop the owner first, then retry.
    """


class DatabaseOwnerLockUnavailable(RuntimeError):
    """Raised when the advisory lock file cannot be opened at all."""


def _locking_supported() -> bool:
    return fcntl is not None


def hold_database_owned(
    db_path: object,
    *,
    blocking: bool = True,
) -> "int | None":
    """Take a SHARED ownership lock and return the file descriptor.

    The caller holds this for as long as it may write to the database. Returns
    ``None`` when advisory locking is unavailable on this platform, so a caller
    can proceed without the guarantee instead of refusing to start.
    """
    if not _locking_supported():
        return None
    lock_path = owner_lock_path(db_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o600)
    except OSError as exc:  # pragma: no cover - permissions
        raise DatabaseOwnerLockUnavailable(
            f"{lock_path}: cannot open advisory lock file: {exc}"
        ) from exc
    flags = fcntl.LOCK_SH | (0 if blocking else fcntl.LOCK_NB)
    try:
        fcntl.flock(fd, flags)
    except OSError:
        os.close(fd)
        raise
    return fd


def release_database_owned(fd: "int | None") -> None:
    """Release a descriptor returned by :func:`hold_database_owned`."""
    if fd is None:
        return
    try:
        if _locking_supported():
            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:  # pragma: no cover - best effort
        pass
    finally:
        try:
            os.close(fd)
        except OSError:  # pragma: no cover
            pass


@contextmanager
def exclusive_database_access(
    db_path: object,
    *,
    blocking: bool = False,
) -> Iterator[None]:
    """Guard a destructive operation (backup, replace, restore) on ``db_path``.

    Raises :class:`DatabaseOwnedByAnotherProcess` when a writer still holds the
    database, which is the case whenever the gateway is running. With
    ``blocking=True`` it waits for the owner to go away instead.
    """
    if not _locking_supported():  # pragma: no cover - Windows
        yield
        return
    lock_path = owner_lock_path(db_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
        try:
            fcntl.flock(fd, flags)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                raise DatabaseOwnedByAnotherProcess(
                    f"{db_path}: database is owned by a running process. "
                    "Stop the gateway (or the session using it) before "
                    "copying, replacing or restoring this file."
                ) from exc
            raise
        try:
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:  # pragma: no cover
                pass
    finally:
        os.close(fd)


def database_is_owned(db_path: object) -> bool:
    """Return True when a running process currently holds the database."""
    if not _locking_supported():  # pragma: no cover - Windows
        return False
    lock_path = owner_lock_path(db_path)
    if not lock_path.exists():
        return False
    try:
        fd = os.open(str(lock_path), os.O_RDWR)
    except OSError:  # pragma: no cover
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        return exc.errno in (errno.EACCES, errno.EAGAIN)
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)
