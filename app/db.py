"""SQLite persistence: annotated sample catalogue, rounds and round snapshots."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS samples (
    sample_no   INTEGER PRIMARY KEY,
    filename    TEXT NOT NULL UNIQUE,
    width       INTEGER NOT NULL,
    height      INTEGER NOT NULL,
    sha256      TEXT NOT NULL,
    source      TEXT NOT NULL DEFAULT 'builtin'
);

CREATE TABLE IF NOT EXISTS sample_annotations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_no   INTEGER NOT NULL REFERENCES samples(sample_no),
    label       TEXT NOT NULL,
    x1          INTEGER NOT NULL,
    y1          INTEGER NOT NULL,
    x2          INTEGER NOT NULL,
    y2          INTEGER NOT NULL,
    revision    INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_sample_annotations_sample
    ON sample_annotations(sample_no);

CREATE TABLE IF NOT EXISTS rounds (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL UNIQUE,
    seed        TEXT NOT NULL,
    crop_width  INTEGER NOT NULL,
    crop_height INTEGER NOT NULL,
    created_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    annotation_rev INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

INSERT INTO meta(key, value) VALUES ('annotation_rev', '0')
    ON CONFLICT(key) DO NOTHING;

-- Idempotency log for batched corrections.
CREATE TABLE IF NOT EXISTS corrections (
    correction_id TEXT PRIMARY KEY,
    expected_rev  INTEGER NOT NULL,
    new_rev       INTEGER NOT NULL,
    payload       TEXT NOT NULL,
    result        TEXT NOT NULL,
    created_at    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

-- Frozen copy of the full annotation set at round open time.
CREATE TABLE IF NOT EXISTS round_annotations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    round_id    INTEGER NOT NULL REFERENCES rounds(id) ON DELETE CASCADE,
    sample_no   INTEGER NOT NULL,
    label       TEXT NOT NULL,
    x1          INTEGER NOT NULL,
    y1          INTEGER NOT NULL,
    x2          INTEGER NOT NULL,
    y2          INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_round_annotations_round_sample
    ON round_annotations(round_id, sample_no);

-- Frozen sample RANGE (identity + image metadata) at round open time.  A round
-- only ever serves the samples that existed when it was opened; batches
-- ingested later are invisible to it even after a restart.
CREATE TABLE IF NOT EXISTS round_samples (
    round_id    INTEGER NOT NULL REFERENCES rounds(id) ON DELETE CASCADE,
    sample_no   INTEGER NOT NULL,
    filename    TEXT NOT NULL,
    source      TEXT NOT NULL DEFAULT 'builtin',
    width       INTEGER NOT NULL,
    height      INTEGER NOT NULL,
    sha256      TEXT NOT NULL,
    PRIMARY KEY (round_id, sample_no)
);

CREATE INDEX IF NOT EXISTS idx_round_samples_round ON round_samples(round_id);

-- Production-line batch intake records.  batch_no is the idempotency key:
-- an identical content fingerprint replays the original sample numbers;
-- the same batch_no with a different fingerprint is a conflict.
CREATE TABLE IF NOT EXISTS batches (
    batch_no     TEXT PRIMARY KEY,
    fingerprint  TEXT NOT NULL,
    item_count   INTEGER NOT NULL,
    sample_nos   TEXT NOT NULL,
    created_at   TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS batch_items (
    batch_no      TEXT NOT NULL REFERENCES batches(batch_no) ON DELETE CASCADE,
    position      INTEGER NOT NULL,
    sample_no     INTEGER NOT NULL REFERENCES samples(sample_no),
    image_sha256  TEXT NOT NULL,
    box_count     INTEGER NOT NULL,
    PRIMARY KEY (batch_no, position)
);

CREATE INDEX IF NOT EXISTS idx_batch_items_sample ON batch_items(sample_no);
"""

# Annotations above this magnitude (in pixels) are rejected as nonsense; the
# real bounds check is against the image size in validate_annotations().
MAX_COORDINATE = 1_000_000


class ConflictError(Exception):
    """Raised when a write cannot be applied because state changed underneath."""


@dataclass(frozen=True)
class Round:
    id: int
    name: str
    seed: str
    crop_width: int
    crop_height: int
    created_at: str
    annotation_rev: int


class Store:
    """Thread-safe SQLite access using one connection per operation.

    WAL mode plus ``BEGIN IMMEDIATE`` on write transactions keeps concurrent
    samplers read-only and fast while corrections are serialised.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._schema_lock = threading.Lock()

    @property
    def data_dir(self) -> Path:
        return Path(self.db_path).resolve().parent

    @property
    def ingested_dir(self) -> Path:
        """Persistent directory for batch-ingested PNGs (inside the data volume)."""
        return self.data_dir / "ingested"

    # -- connection helpers -------------------------------------------------

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 30000")
        try:
            yield conn
        finally:
            conn.close()

    def init(self) -> None:
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.ingested_dir.mkdir(parents=True, exist_ok=True)
        with self._schema_lock, self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.executescript(SCHEMA)
            self._migrate(conn)

    @staticmethod
    def _migrate(conn: sqlite3.Connection) -> None:
        """Upgrade databases created by earlier releases.

        * ``samples.source`` distinguishes baked-in images (``builtin`` under
          ``PLATE_SAMPLES_DIR``) from batch-ingested images (``ingested`` under
          the data directory).
        * ``round_samples`` backfills every pre-upgrade round with the catalogue
          that exists at upgrade time, so old rounds keep serving exactly the
          samples they had when opened (the intake feature did not exist yet).
        """
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(samples)")}
        if "source" not in columns:
            conn.execute(
                "ALTER TABLE samples ADD COLUMN source TEXT NOT NULL DEFAULT 'builtin'"
            )
        for round_row in conn.execute("SELECT id FROM rounds").fetchall():
            round_id = int(round_row["id"])
            count = conn.execute(
                "SELECT COUNT(*) AS n FROM round_samples WHERE round_id = ?",
                (round_id,),
            ).fetchone()["n"]
            if int(count) == 0:
                conn.execute(
                    """
                    INSERT INTO round_samples
                        (round_id, sample_no, filename, source, width, height, sha256)
                    SELECT ?, sample_no, filename, source, width, height, sha256
                    FROM samples
                    """,
                    (round_id,),
                )

    # -- catalogue ----------------------------------------------------------

    def replace_catalogue(self, manifest: dict[str, Any]) -> None:
        """Load ``samples/manifest.json`` into the DB idempotently.

        Annotations are only (re)seeded when the sample's definition changed
        relative to what is stored, so trainer corrections are not wiped on
        every container start.
        """
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                for entry in manifest["samples"]:
                    sample_no = int(entry["sample_no"])
                    row = conn.execute(
                        "SELECT sha256 FROM samples WHERE sample_no = ?", (sample_no,)
                    ).fetchone()
                    # Spec: annotations for round snapshots. A sample is only
                    # reseeded if it is new or its image changed.
                    if row is None or row["sha256"] != entry["sha256"]:
                        conn.execute(
                            """
                            INSERT INTO samples(sample_no, filename, width, height, sha256)
                            VALUES (?, ?, ?, ?, ?)
                            ON CONFLICT(sample_no) DO UPDATE SET
                                filename = excluded.filename,
                                width = excluded.width,
                                height = excluded.height,
                                sha256 = excluded.sha256
                            """,
                            (
                                sample_no,
                                entry["file"],
                                int(entry["width"]),
                                int(entry["height"]),
                                entry["sha256"],
                            ),
                        )
                        conn.execute(
                            "DELETE FROM sample_annotations WHERE sample_no = ?",
                            (sample_no,),
                        )
                        conn.executemany(
                            """
                            INSERT INTO sample_annotations
                                (sample_no, label, x1, y1, x2, y2, revision)
                            VALUES (?, ?, ?, ?, ?, ?, 0)
                            """,
                            [
                                (
                                    sample_no,
                                    a["label"],
                                    int(a["x1"]),
                                    int(a["y1"]),
                                    int(a["x2"]),
                                    int(a["y2"]),
                                )
                                for a in entry.get("annotations", [])
                            ],
                        )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_sample(self, sample_no: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM samples WHERE sample_no = ?", (sample_no,)
            ).fetchone()
        return dict(row) if row else None

    def list_samples(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM samples ORDER BY sample_no"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_annotations(self, sample_no: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            return self._get_annotations(conn, sample_no)

    @staticmethod
    def _get_annotations(conn: sqlite3.Connection, sample_no: int) -> list[dict[str, Any]]:
        rows = conn.execute(
            """
            SELECT label, x1, y1, x2, y2 FROM sample_annotations
            WHERE sample_no = ? ORDER BY id
            """,
            (sample_no,),
        ).fetchall()
        return [dict(r) for r in rows]

    # -- rounds -------------------------------------------------------------

    def create_round(
        self, name: str, seed: str, crop_width: int, crop_height: int
    ) -> Round:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute(
                    "SELECT * FROM rounds WHERE name = ?", (name,)
                ).fetchone()
                if existing is not None:
                    conn.execute("ROLLBACK")
                    raise ConflictError(f"round name already exists: {name}")
                annotation_rev = self._read_revision(conn)
                cursor = conn.execute(
                    """
                    INSERT INTO rounds(name, seed, crop_width, crop_height, annotation_rev)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (name, seed, crop_width, crop_height, annotation_rev),
                )
                round_id = int(cursor.lastrowid)
                conn.execute(
                    """
                    INSERT INTO round_annotations(round_id, sample_no, label, x1, y1, x2, y2)
                    SELECT ?, sample_no, label, x1, y1, x2, y2
                    FROM sample_annotations
                    """,
                    (round_id,),
                )
                # Freeze the full visible sample RANGE with image metadata.
                # Later batch intake only adds rows; this round never sees them.
                conn.execute(
                    """
                    INSERT INTO round_samples
                        (round_id, sample_no, filename, source, width, height, sha256)
                    SELECT ?, sample_no, filename, source, width, height, sha256
                    FROM samples
                    """,
                    (round_id,),
                )
                conn.execute("COMMIT")
            except ConflictError:
                raise
            except Exception:
                conn.execute("ROLLBACK")
                raise
            row = conn.execute(
                "SELECT * FROM rounds WHERE id = ?", (round_id,)
            ).fetchone()
        return _to_round(row)

    @staticmethod
    def _read_revision(conn: sqlite3.Connection) -> int:
        row = conn.execute(
            "SELECT value FROM meta WHERE key = 'annotation_rev'"
        ).fetchone()
        return int(row["value"]) if row else 0

    def annotation_revision(self) -> int:
        with self._connect() as conn:
            return self._read_revision(conn)

    def get_round(self, name: str) -> Round | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM rounds WHERE name = ?", (name,)
            ).fetchone()
        return _to_round(row) if row else None

    def list_rounds(self) -> list[Round]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM rounds ORDER BY id").fetchall()
        return [_to_round(r) for r in rows]

    def list_round_annotations(self, round_id: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT sample_no, label, x1, y1, x2, y2
                FROM round_annotations WHERE round_id = ?
                ORDER BY sample_no, id
                """,
                (round_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_round_annotations(
        self, round_id: int, sample_no: int
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT label, x1, y1, x2, y2 FROM round_annotations
                WHERE round_id = ? AND sample_no = ? ORDER BY id
                """,
                (round_id, sample_no),
            ).fetchall()
        return [dict(r) for r in rows]

    # -- frozen round sample range ------------------------------------------

    def list_round_samples(self, round_id: int) -> list[dict[str, Any]]:
        """The exact sample set (with image metadata) frozen at round open."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT sample_no, filename, source, width, height, sha256
                FROM round_samples WHERE round_id = ? ORDER BY sample_no
                """,
                (round_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_round_sample(
        self, round_id: int, sample_no: int
    ) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT sample_no, filename, source, width, height, sha256
                FROM round_samples WHERE round_id = ? AND sample_no = ?
                """,
                (round_id, sample_no),
            ).fetchone()
        return dict(row) if row else None

    # -- corrections --------------------------------------------------------

    def correct_annotations(
        self,
        correction_id: str,
        expected_rev: int,
        updates: list[dict[str, Any]],
    ) -> tuple[int, list[dict[str, Any]], bool]:
        """Atomically refine annotations of one or more samples.

        ``updates`` maps a sample number to its complete replacement box list.
        Every box is validated before the transaction commits; any out-of-bounds
        box aborts the whole batch ("退回整批").  The call is idempotent by
        ``correction_id``; replaying one returns the original result.
        """
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                applied = self._apply_correction(
                    conn, correction_id, expected_rev, updates
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return applied

    @staticmethod
    def _apply_correction(
        conn: sqlite3.Connection,
        correction_id: str,
        expected_rev: int,
        updates: list[dict[str, Any]],
    ) -> tuple[int, list[dict[str, Any]], bool]:
        current_rev = Store._read_revision(conn)

        replay = conn.execute(
            "SELECT * FROM corrections WHERE correction_id = ?", (correction_id,)
        ).fetchone()
        if replay is not None:
            if replay["payload"] != _canonical(updates):
                raise ConflictError(
                    "correction_id was already used with a different payload"
                )
            return int(replay["new_rev"]), json.loads(replay["result"]), True

        if expected_rev != current_rev:
            raise ConflictError(
                f"annotation revision mismatch: expected {expected_rev}, "
                f"current {current_rev}; reload and retry"
            )

        # Validate and normalise everything first.
        normalised: list[dict[str, Any]] = []
        seen: set[int] = set()
        for update in updates:
            sample_no = int(update["sample_no"])
            if sample_no in seen:
                raise ConflictError(f"sample {sample_no} listed twice in one batch")
            seen.add(sample_no)
            sample = conn.execute(
                "SELECT width, height FROM samples WHERE sample_no = ?", (sample_no,)
            ).fetchone()
            if sample is None:
                raise LookupError(f"sample {sample_no} not found")
            width, height = int(sample["width"]), int(sample["height"])
            boxes = []
            for index, box in enumerate(update["boxes"]):
                label = str(box["label"]).strip()
                if not label:
                    raise ValueError(f"sample {sample_no} box {index}: empty label")
                if len(label) > 64:
                    raise ValueError(f"sample {sample_no} box {index}: label too long")
                coords = []
                for key in ("x1", "y1", "x2", "y2"):
                    value = box[key]
                    if not isinstance(value, int):
                        raise ValueError(
                            f"sample {sample_no} box {index}: {key} must be an integer"
                        )
                    if abs(value) > MAX_COORDINATE:
                        raise ValueError(
                            f"sample {sample_no} box {index}: {key} out of range"
                        )
                    coords.append(value)
                x1, y1, x2, y2 = coords
                if x2 <= x1 or y2 <= y1:
                    raise ValueError(
                        f"sample {sample_no} box {index}: box must have positive area"
                    )
                if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
                    raise ValueError(
                        f"sample {sample_no} box {index}: box exceeds image bounds "
                        f"{width}x{height}"
                    )
                boxes.append(
                    {"label": label, "x1": x1, "y1": y1, "x2": x2, "y2": y2}
                )
            normalised.append({"sample_no": sample_no, "boxes": boxes})

        new_rev = current_rev + 1
        for update in normalised:
            sample_no = update["sample_no"]
            conn.execute(
                "DELETE FROM sample_annotations WHERE sample_no = ?", (sample_no,)
            )
            conn.executemany(
                """
                INSERT INTO sample_annotations
                    (sample_no, label, x1, y1, x2, y2, revision)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (sample_no, b["label"], b["x1"], b["y1"], b["x2"], b["y2"], new_rev)
                    for b in update["boxes"]
                ],
            )
        conn.execute(
            """
            INSERT INTO meta(key, value) VALUES ('annotation_rev', ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (str(new_rev),),
        )
        result = [
            {"sample_no": u["sample_no"], "revision": new_rev, "box_count": len(u["boxes"])}
            for u in normalised
        ]
        conn.execute(
            """
            INSERT INTO corrections(correction_id, expected_rev, new_rev, payload, result)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                correction_id,
                expected_rev,
                new_rev,
                _canonical(updates),
                json.dumps(result, sort_keys=True),
            ),
        )
        return new_rev, result, False

    # -- batch intake -------------------------------------------------------

    def commit_intake(
        self,
        batch_no: str,
        fingerprint: str,
        items: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Atomically publish one fully validated batch.

        ``items`` is a list of ``{"data": bytes, "sha256", "width", "height",
        "boxes": [...]}`` in upload order.  Validation already happened in
        :mod:`app.intake`; this allocates sample numbers, publishes the PNG
        files (temp file + atomic rename inside the data directory) and writes
        the catalogue / batch rows in one ``BEGIN IMMEDIATE`` transaction.

        A known ``batch_no`` with the same fingerprint replays the original
        numbers (``replayed=True``); the same batch number with a different
        fingerprint raises :class:`ConflictError`.  Any failure rolls the DB
        back and removes files published by this attempt, so a rejected batch
        leaves the catalogue directory as it was.
        """
        ingested = self.ingested_dir
        ingested.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            published: list[Path] = []
            try:
                existing = conn.execute(
                    "SELECT fingerprint FROM batches WHERE batch_no = ?",
                    (batch_no,),
                ).fetchone()
                if existing is not None:
                    if existing["fingerprint"] != fingerprint:
                        raise ConflictError(
                            f"batch {batch_no!r} already exists with different content"
                        )
                    replay_samples = self._batch_sample_rows(conn, batch_no)
                    conn.execute("COMMIT")
                    return {
                        "replayed": True,
                        "batch_no": batch_no,
                        "samples": replay_samples,
                    }

                max_row = conn.execute(
                    "SELECT COALESCE(MAX(sample_no), 0) AS m FROM samples"
                ).fetchone()
                next_no = int(max_row["m"]) + 1
                assigned = list(range(next_no, next_no + len(items)))

                # Parent batch row first so batch_items satisfies its FK.
                conn.execute(
                    """
                    INSERT INTO batches(batch_no, fingerprint, item_count, sample_nos)
                    VALUES (?, ?, ?, ?)
                    """,
                    (batch_no, fingerprint, len(items), json.dumps(assigned)),
                )

                out_samples: list[dict[str, Any]] = []
                for position, (item, sample_no) in enumerate(zip(items, assigned)):
                    filename = f"sample_{sample_no:06d}.png"
                    final_path = ingested / filename
                    tmp_path = ingested / (
                        f".{filename}.{os.getpid()}.{threading.get_ident()}.tmp"
                    )
                    try:
                        tmp_path.write_bytes(item["data"])
                        os.replace(tmp_path, final_path)
                    except Exception:
                        try:
                            tmp_path.unlink()
                        except OSError:
                            pass
                        raise
                    published.append(final_path)

                    conn.execute(
                        """
                        INSERT INTO samples(
                            sample_no, filename, width, height, sha256, source
                        ) VALUES (?, ?, ?, ?, ?, 'ingested')
                        """,
                        (
                            sample_no,
                            filename,
                            int(item["width"]),
                            int(item["height"]),
                            item["sha256"],
                        ),
                    )
                    conn.executemany(
                        """
                        INSERT INTO sample_annotations
                            (sample_no, label, x1, y1, x2, y2, revision)
                        VALUES (?, ?, ?, ?, ?, ?, 0)
                        """,
                        [
                            (
                                sample_no,
                                b["label"],
                                int(b["x1"]),
                                int(b["y1"]),
                                int(b["x2"]),
                                int(b["y2"]),
                            )
                            for b in item["boxes"]
                        ],
                    )
                    conn.execute(
                        """
                        INSERT INTO batch_items(
                            batch_no, position, sample_no, image_sha256, box_count
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            batch_no,
                            position,
                            sample_no,
                            item["sha256"],
                            len(item["boxes"]),
                        ),
                    )
                    out_samples.append(
                        {
                            "index": position,
                            "sample_no": sample_no,
                            "file": filename,
                            "width": int(item["width"]),
                            "height": int(item["height"]),
                            "sha256": item["sha256"],
                            "box_count": len(item["boxes"]),
                        }
                    )

                conn.execute("COMMIT")
                return {
                    "replayed": False,
                    "batch_no": batch_no,
                    "samples": out_samples,
                }
            except ConflictError:
                self._rollback_quiet(conn)
                self._remove_files(published)
                raise
            except Exception:
                self._rollback_quiet(conn)
                self._remove_files(published)
                raise

    @staticmethod
    def _rollback_quiet(conn: sqlite3.Connection) -> None:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass

    @staticmethod
    def _remove_files(paths: list[Path]) -> None:
        for path in paths:
            try:
                Path(path).unlink()
            except FileNotFoundError:
                pass
            except OSError:
                pass

    @staticmethod
    def _batch_sample_rows(
        conn: sqlite3.Connection, batch_no: str
    ) -> list[dict[str, Any]]:
        rows = conn.execute(
            """
            SELECT bi.position      AS position,
                   bi.sample_no     AS sample_no,
                   bi.image_sha256  AS image_sha256,
                   bi.box_count     AS box_count,
                   s.filename       AS filename,
                   s.width          AS width,
                   s.height         AS height
            FROM batch_items AS bi
            JOIN samples AS s ON s.sample_no = bi.sample_no
            WHERE bi.batch_no = ?
            ORDER BY bi.position
            """,
            (batch_no,),
        ).fetchall()
        return [
            {
                "index": int(r["position"]),
                "sample_no": int(r["sample_no"]),
                "file": r["filename"],
                "width": int(r["width"]),
                "height": int(r["height"]),
                "sha256": r["image_sha256"],
                "box_count": int(r["box_count"]),
            }
            for r in rows
        ]

    def get_batch(self, batch_no: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM batches WHERE batch_no = ?", (batch_no,)
            ).fetchone()
            if row is None:
                return None
            samples = self._batch_sample_rows(conn, batch_no)
            return {
                "batch_no": row["batch_no"],
                "fingerprint": row["fingerprint"],
                "item_count": int(row["item_count"]),
                "created_at": row["created_at"],
                "samples": samples,
            }

    def list_batches(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT batch_no FROM batches ORDER BY rowid"
            ).fetchall()
            return [
                {
                    "batch_no": r["batch_no"],
                    **(self.get_batch(r["batch_no"]) or {}),
                }
                for r in rows
            ]


def _canonical(updates: list[dict[str, Any]]) -> str:
    return json.dumps(updates, sort_keys=True, separators=(",", ":"))


def _to_round(row: sqlite3.Row) -> Round:
    return Round(
        id=int(row["id"]),
        name=row["name"],
        seed=row["seed"],
        crop_width=int(row["crop_width"]),
        crop_height=int(row["crop_height"]),
        created_at=row["created_at"],
        annotation_rev=int(row["annotation_rev"]),
    )
