"""Tests for production-line batch intake and frozen per-round sample ranges."""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
BUILTIN_DIR = ROOT / "samples"

# The built-in catalogue is fixed at 12 images of 960x640; every fresh test
# database therefore assigns ingested sample numbers starting at 13.
FIRST_INTAKE_NO = 13
REFERENCE_W, REFERENCE_H = 960, 640


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Fresh app + data dir; built-in samples come from the real samples/."""
    monkeypatch.setenv("PLATE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PLATE_DB_PATH", str(tmp_path / "data" / "plate.db"))
    monkeypatch.setenv("PLATE_CACHE_DIR", str(tmp_path / "data" / "crops"))
    monkeypatch.setenv("PLATE_SAMPLES_DIR", str(BUILTIN_DIR))
    import app.main as main_module

    main_module = importlib.reload(main_module)
    with TestClient(main_module.app) as test_client:
        yield test_client


def builtin_png(sample_no: int) -> bytes:
    return (BUILTIN_DIR / f"sample_{sample_no:04d}.png").read_bytes()


def make_png(size=(REFERENCE_W, REFERENCE_H), color=(110, 120, 128)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def post_batch(client, batch_no, images, items=None):
    """``images``: list of (filename, bytes). ``items``: Python list or None."""
    files = [("images", (name, data, "image/png")) for name, data in images]
    data = {"batch_no": batch_no}
    if items is not None:
        data["items"] = json.dumps(items)
    return client.post("/batches", data=data, files=files)


def signature(sample: dict) -> tuple:
    return (
        sample["crop"]["x"],
        sample["crop"]["y"],
        sample["image_sha256"],
        tuple(
            (b["label"], b["x1"], b["y1"], b["x2"], b["y2"], b["clipped"])
            for b in sample["annotations"]
        ),
    )


def intake_box(label="scratch", x1=20, y1=30, x2=200, y2=120):
    return {"label": label, "x1": x1, "y1": y1, "x2": x2, "y2": y2}


# ---------------------------------------------------------------------------
# Happy path: numbers, files, annotations, defect-free images
# ---------------------------------------------------------------------------


def test_batch_intake_assigns_numbers_and_persists_images_and_boxes(client, tmp_path):
    png_a = builtin_png(1)
    png_b = builtin_png(2)
    items = [
        {"boxes": [intake_box("scratch", 10, 10, 180, 90),
                   intake_box("pit", 400, 400, 430, 430)]},
        {"boxes": []},  # defect-free image is allowed
    ]
    response = post_batch(
        client, "BATCH-001",
        [("line_a.png", png_a), ("line_b.png", png_b)],
        items,
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["batch_no"] == "BATCH-001"
    assert body["replayed"] is False
    assert body["item_count"] == 2
    assert body["catalogue_sample_count"] == 14
    assert [s["sample_no"] for s in body["samples"]] == [13, 14]
    assert [s["index"] for s in body["samples"]] == [0, 1]
    assert body["samples"][0]["sha256"] == hashlib.sha256(png_a).hexdigest()
    assert body["samples"][0]["box_count"] == 2
    assert body["samples"][1]["box_count"] == 0

    # Raw bytes were published into the persistent data directory, unchanged.
    stored_a = tmp_path / "data" / "ingested" / "sample_000013.png"
    stored_b = tmp_path / "data" / "ingested" / "sample_000014.png"
    assert stored_a.read_bytes() == png_a
    assert stored_b.read_bytes() == png_b

    # Live catalogue + original image endpoint serve the new samples.
    catalogue = client.get("/samples").json()
    assert [s["sample_no"] for s in catalogue["samples"]][-2:] == [13, 14]
    detail = client.get("/samples/13").json()
    assert detail["width"] == 960 and detail["height"] == 640
    assert [(b["label"], b["x1"], b["y1"], b["x2"], b["y2"]) for b in detail["annotations"]] == [
        ("scratch", 10, 10, 180, 90),
        ("pit", 400, 400, 430, 430),
    ]
    image = client.get("/samples/13/image")
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/png"
    assert image.content == png_a
    assert client.get("/samples/14").json()["annotations"] == []

    # Batch query endpoints expose the number mapping.
    listed = client.get("/batches").json()["batches"]
    assert [b["batch_no"] for b in listed] == ["BATCH-001"]
    record = client.get("/batches/BATCH-001").json()
    assert [s["sample_no"] for s in record["samples"]] == [13, 14]
    assert client.get("/batches/missing").status_code == 404
    assert client.get("/health").json()["batches"] == 1


def test_omitting_items_treats_all_images_as_defect_free(client):
    response = post_batch(client, "NO-BOXES", [("clean.png", builtin_png(3))])
    assert response.status_code == 201, response.text
    sample_no = response.json()["samples"][0]["sample_no"]
    assert sample_no == FIRST_INTAKE_NO
    assert client.get(f"/samples/{sample_no}").json()["annotations"] == []


# ---------------------------------------------------------------------------
# Whole-batch rejection: bad images / out-of-bounds boxes / malformed request
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload_name,payload_bytes,reason_fragment",
    [
        ("not_png.png", b"this is definitely not a PNG file", "PNG signature"),
        ("truncated.png", builtin_png(1)[: len(builtin_png(1)) // 2], "cannot decode"),
        ("tiny.png", make_png(size=(120, 80)), "does not match"),
    ],
)
def test_bad_image_rejects_entire_batch_and_leaves_directory(
    client, tmp_path, payload_name, payload_bytes, reason_fragment
):
    before = client.get("/samples").json()["samples"]
    response = post_batch(
        client, "BAD-IMAGE",
        [("good.png", builtin_png(1)), (payload_name, payload_bytes)],
        [{"boxes": []}, {"boxes": [intake_box()]}],
    )
    assert response.status_code == 422, response.text
    body = response.json()
    assert body["code"] == "bad_image"
    assert reason_fragment in body["message"]

    # Catalogue untouched: still exactly the 12 built-ins.
    after = client.get("/samples").json()["samples"]
    assert [s["sample_no"] for s in after] == [s["sample_no"] for s in before] == list(range(1, 13))
    assert client.get("/batches").json()["batches"] == []

    # Nothing was published into the ingested directory (no partial files).
    ingested = tmp_path / "data" / "ingested"
    assert sorted(p.name for p in ingested.iterdir()) == []


def test_out_of_bounds_box_rejects_whole_batch_and_does_not_consume_numbers(client, tmp_path):
    rev = client.get("/revision").json()["annotation_revision"]
    response = post_batch(
        client, "BAD-BOX",
        [("ok1.png", builtin_png(1)), ("ok2.png", builtin_png(2))],
        [
            {"boxes": [intake_box("scratch", 10, 10, 100, 80)]},
            {"boxes": [intake_box("pit", 900, 600, 961, 640)]},  # x2 = 961 > width
        ],
    )
    assert response.status_code == 422, response.text
    body = response.json()
    assert body["code"] == "invalid_annotation"
    assert "exceeds image bounds" in body["message"]
    assert body["details"][0]["image_index"] == 1

    assert client.get("/revision").json()["annotation_revision"] == rev
    assert len(client.get("/samples").json()["samples"]) == 12
    assert client.get("/batches").json()["batches"] == []
    assert list((tmp_path / "data" / "ingested").iterdir()) == []

    # The rejected attempt must not have consumed sample number 13: the next
    # valid batch starts at 13 again.
    retry = post_batch(
        client, "GOOD-AFTER-ROLLBACK",
        [("retry.png", builtin_png(3))],
        [{"boxes": []}],
    )
    assert retry.status_code == 201, retry.text
    assert retry.json()["samples"][0]["sample_no"] == 13


def test_degenerate_and_negative_boxes_are_rejected(client):
    for box in (
        intake_box(x1=10, y1=10, x2=10, y2=20),       # zero width
        intake_box(x1=-1, y1=0, x2=10, y2=10),        # negative origin
        {"label": "  ", "x1": 1, "y1": 1, "x2": 5, "y2": 5},  # blank label
    ):
        response = post_batch(
            client, f"BAD-{box['x1']}-{box['x2']}",
            [("x.png", builtin_png(1))], [{"boxes": [box]}],
        )
        assert response.status_code == 422, (box, response.text)
        assert response.json()["code"] == "invalid_annotation"
    assert len(client.get("/samples").json()["samples"]) == 12


def test_items_count_mismatch_and_bad_json_rejected(client):
    r = post_batch(
        client, "COUNT-MISMATCH",
        [("a.png", builtin_png(1)), ("b.png", builtin_png(2))],
        [{"boxes": []}],  # one spec for two images
    )
    assert r.status_code == 422 and r.json()["code"] == "invalid_intake"

    r = client.post(
        "/batches",
        data={"batch_no": "BAD-JSON", "items": "{not json"},
        files=[("images", ("a.png", builtin_png(1), "image/png"))],
    )
    assert r.status_code == 422 and r.json()["code"] == "invalid_intake"

    r = client.post(
        "/batches",
        data={"batch_no": "bad batch name!"},
        files=[("images", ("a.png", builtin_png(1), "image/png"))],
    )
    assert r.status_code == 422  # batch_no pattern via validation envelope
    assert r.json()["code"] == "validation_error"


# ---------------------------------------------------------------------------
# Batch number idempotency / conflict
# ---------------------------------------------------------------------------


def test_same_batch_identical_reupload_reuses_numbers(client):
    images = [("a.png", builtin_png(5)), ("b.png", builtin_png(6))]
    items = [
        {"boxes": [intake_box("stain", 100, 100, 200, 200)]},
        {"boxes": []},
    ]
    first = post_batch(client, "IDEM", images, items)
    assert first.status_code == 201
    first_nos = [s["sample_no"] for s in first.json()["samples"]]

    # Exact same multipart payload again -> replay with the same numbers.
    second = post_batch(client, "IDEM", images, items)
    assert second.status_code == 200, second.text
    replay = second.json()
    assert replay["replayed"] is True
    assert [s["sample_no"] for s in replay["samples"]] == first_nos
    assert replay["samples"][0]["sha256"] == first.json()["samples"][0]["sha256"]
    assert len(client.get("/samples").json()["samples"]) == 14

    # Same batch number but changed annotation content -> conflict, no writes.
    changed = [
        {"boxes": [intake_box("crack", 100, 100, 201, 200)]},  # one coord moved
        {"boxes": []},
    ]
    clash = post_batch(client, "IDEM", images, changed)
    assert clash.status_code == 409
    assert clash.json()["code"] == "batch_conflict"
    record = client.get("/batches/IDEM").json()
    assert [s["sample_no"] for s in record["samples"]] == first_nos
    assert record["samples"][0]["box_count"] == 1
    assert len(client.get("/samples").json()["samples"]) == 14

    # Changed image bytes under the same batch number is also a conflict.
    clash_img = post_batch(
        client, "IDEM", [("a.png", builtin_png(7)), ("b.png", builtin_png(6))], items
    )
    assert clash_img.status_code == 409 and clash_img.json()["code"] == "batch_conflict"


# ---------------------------------------------------------------------------
# Round visibility: before / during / after intake, frozen ranges
# ---------------------------------------------------------------------------


def test_round_before_intake_is_frozen_to_old_range(client):
    opened = client.post(
        "/rounds", json={"name": "pre-intake", "seed": 42,
                         "crop_width": 320, "crop_height": 240}
    )
    assert opened.status_code == 201, opened.text
    before_sig = signature(client.get("/rounds/pre-intake/samples/6").json())

    # Place the new sample's box so it certainly intersects the post-intake
    # round's deterministic crop for (seed=7, sample 13).
    from app.sampling import crop_origin

    cx, cy = crop_origin("7", 13, REFERENCE_W, REFERENCE_H, 320, 240)
    cover_box = {
        "label": "scratch",
        "x1": max(0, cx - 4),
        "y1": max(0, cy - 4),
        "x2": min(REFERENCE_W, cx + 320 + 4),
        "y2": min(REFERENCE_H, cy + 240 + 4),
    }
    intake = post_batch(
        client, "VISIBLE-BATCH",
        [("new1.png", builtin_png(1)), ("new2.png", builtin_png(2))],
        [{"boxes": [cover_box]}, {"boxes": []}],
    )
    assert intake.status_code == 201
    new_nos = [s["sample_no"] for s in intake.json()["samples"]]
    assert new_nos == [13, 14]

    # The pre-intake round still reports exactly the 12 opening samples...
    detail = client.get("/rounds/pre-intake").json()
    assert detail["sample_count"] == 12
    snapshot = client.get("/rounds/pre-intake/snapshot").json()
    assert [s["sample_no"] for s in snapshot["samples"]] == list(range(1, 13))
    # ...and cannot reach the newly ingested samples by number.
    missing = client.get("/rounds/pre-intake/samples/13")
    assert missing.status_code == 404 and missing.json()["code"] == "sample_not_found"
    batch_missing = client.post(
        "/rounds/pre-intake/batch", json={"sample_nos": [6, 13]}
    )
    assert batch_missing.status_code == 404
    assert [d["sample_no"] for d in batch_missing.json()["details"]] == [13]
    # Existing samples keep their opening-time deterministic signature.
    assert signature(client.get("/rounds/pre-intake/samples/6").json()) == before_sig

    # A round opened after commit sees the whole post-intake directory.
    after = client.post(
        "/rounds", json={"name": "post-intake", "seed": 7,
                         "crop_width": 320, "crop_height": 240}
    )
    assert after.status_code == 201
    assert after.json()["sample_count"] == 14
    s13 = client.get("/rounds/post-intake/samples/13").json()
    assert s13["sample_no"] == 13
    assert len(s13["annotations"]) == 1
    assert s13["annotations"][0]["label"] == "scratch"
    s14 = client.get("/rounds/post-intake/samples/14").json()
    assert s14["annotations"] == [] and s14["dropped_outside"] == 0
    post_snapshot = client.get("/rounds/post-intake/snapshot").json()
    assert [s["sample_no"] for s in post_snapshot["samples"]][-2:] == [13, 14]
    frozen13 = next(s for s in post_snapshot["samples"] if s["sample_no"] == 13)
    assert frozen13["annotations"][0]["x1"] == cover_box["x1"]
    assert frozen13["annotations"][0]["y1"] == cover_box["y1"]


def test_round_opened_while_batch_is_being_validated_sees_pre_state(
    client, monkeypatch
):
    """Deterministic interleaving: hold validation open with a barrier."""
    import app.main as main_module

    pre = client.post(
        "/rounds", json={"name": "pre", "seed": 1, "crop_width": 320, "crop_height": 240}
    )
    assert pre.status_code == 201

    png_a, png_b = builtin_png(1), builtin_png(2)
    files = [
        ("images", ("a.png", png_a, "image/png")),
        ("images", ("b.png", png_b, "image/png")),
    ]
    data = {
        "batch_no": "DURING-IMPORT",
        "items": json.dumps([
            {"boxes": [intake_box("pit", 10, 10, 50, 50)]},
            {"boxes": []},
        ]),
    }

    entered = threading.Event()
    release = threading.Event()
    real_validate = main_module.validate_intake

    def slow_validate(*args, **kwargs):
        entered.set()
        if not release.wait(timeout=20):
            raise RuntimeError("validation barrier timed out")
        return real_validate(*args, **kwargs)

    monkeypatch.setattr(main_module, "validate_intake", slow_validate)

    outcome: dict = {}

    def run_intake() -> None:
        outcome["response"] = client.post("/batches", data=data, files=files)

    worker = threading.Thread(target=run_intake, daemon=True)
    worker.start()
    assert entered.wait(timeout=10), "intake never entered validation"

    # The batch is still being validated (no catalogue transaction yet):
    # opening a round and sampling now must see the pre-intake directory.
    during = client.post(
        "/rounds", json={"name": "during", "seed": 2,
                         "crop_width": 320, "crop_height": 240}
    )
    assert during.status_code == 201, during.text
    assert during.json()["sample_count"] == 12
    assert client.get("/rounds/during/samples/13").status_code == 404
    snap = client.get("/rounds/during/snapshot").json()
    assert [s["sample_no"] for s in snap["samples"]] == list(range(1, 13))
    assert client.get("/rounds/pre/samples/1").status_code == 200

    # Let validation + commit finish.
    release.set()
    worker.join(timeout=20)
    assert not worker.is_alive()
    response = outcome["response"]
    assert response.status_code == 201, response.text
    assert [s["sample_no"] for s in response.json()["samples"]] == [13, 14]

    # The round that opened during import remains on the pre-state range...
    assert client.get("/rounds/during").json()["sample_count"] == 12
    assert client.get("/rounds/during/samples/13").status_code == 404
    # ...while a round opened after commit sees the full new directory.
    post = client.post(
        "/rounds", json={"name": "post", "seed": 3,
                         "crop_width": 320, "crop_height": 240}
    )
    assert post.status_code == 201
    assert post.json()["sample_count"] == 14
    assert client.get("/rounds/post/samples/13").status_code == 200


def test_concurrent_rounds_and_intake_never_see_partial_batch(client):
    """Many rounds opened concurrently with one intake; each sees 12 or 13."""
    png = builtin_png(8)

    def open_round(i: int):
        return client.post(
            "/rounds", json={"name": f"race-{i}", "seed": i,
                             "crop_width": 320, "crop_height": 240}
        ).json()["sample_count"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        intake_future = pool.submit(
            post_batch, client, "RACE-BATCH",
            [("race.png", png)], [{"boxes": []}],
        )
        counts = list(pool.map(open_round, range(16)))
        response = intake_future.result(timeout=30)

    assert response.status_code == 201, response.text
    assert response.json()["samples"][0]["sample_no"] == 13
    assert all(count in (12, 13) for count in counts), counts
    # Every round ends up internally consistent with its reported count.
    for i in range(16):
        name = f"race-{i}"
        recorded = client.get(f"/rounds/{name}").json()["sample_count"]
        snap_n = len(client.get(f"/rounds/{name}/snapshot").json()["samples"])
        assert recorded == snap_n


# ---------------------------------------------------------------------------
# Restart persistence and upgrade migration
# ---------------------------------------------------------------------------


def test_intake_and_round_ranges_survive_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("PLATE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PLATE_DB_PATH", str(tmp_path / "data" / "plate.db"))
    monkeypatch.setenv("PLATE_CACHE_DIR", str(tmp_path / "data" / "crops"))
    monkeypatch.setenv("PLATE_SAMPLES_DIR", str(BUILTIN_DIR))
    import app.main as main_module

    main_module = importlib.reload(main_module)
    with TestClient(main_module.app) as first:
        assert first.post(
            "/rounds", json={"name": "legacy-round", "seed": 42,
                             "crop_width": 320, "crop_height": 240}
        ).status_code == 201
        before_sig = signature(first.get("/rounds/legacy-round/samples/6").json())

        png1, png2 = builtin_png(3), builtin_png(4)
        resp = post_batch(
            first, "PERSIST-1",
            [("p1.png", png1), ("p2.png", png2)],
            [{"boxes": [intake_box("crack", 10, 10, 200, 120)]}, {"boxes": []}],
        )
        assert resp.status_code == 201, resp.text
        assert [s["sample_no"] for s in resp.json()["samples"]] == [13, 14]
        assert first.post(
            "/rounds", json={"name": "after-intake", "seed": 7,
                             "crop_width": 320, "crop_height": 240}
        ).status_code == 201
        new_sig_13 = signature(first.get("/rounds/after-intake/samples/13").json())

    # Simulate a restart: new process-state import and a cold render cache.
    shutil.rmtree(tmp_path / "data" / "crops", ignore_errors=True)
    main_module = importlib.reload(main_module)
    with TestClient(main_module.app) as second:
        health = second.get("/health").json()
        assert health["samples"] == 14 and health["batches"] == 1

        # New images are still reachable by their original assigned numbers.
        image = second.get("/samples/13/image")
        assert image.status_code == 200
        assert hashlib.sha256(image.content).hexdigest() == hashlib.sha256(png1).hexdigest()
        record = second.get("/batches/PERSIST-1").json()
        assert [s["sample_no"] for s in record["samples"]] == [13, 14]

        # Pre-intake round keeps its 12-sample range and frozen signature.
        assert second.get("/rounds/legacy-round").json()["sample_count"] == 12
        assert second.get("/rounds/legacy-round/samples/13").status_code == 404
        assert signature(
            second.get("/rounds/legacy-round/samples/6").json()
        ) == before_sig

        # Post-intake round keeps serving sample 13 identically.
        assert signature(
            second.get("/rounds/after-intake/samples/13").json()
        ) == new_sig_13


def test_pre_upgrade_round_is_backfilled_with_then_existing_samples(tmp_path, monkeypatch):
    """A database created by the pre-intake release (old schema) upgrades cleanly."""
    import sqlite3

    monkeypatch.setenv("PLATE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PLATE_DB_PATH", str(tmp_path / "data" / "plate.db"))
    monkeypatch.setenv("PLATE_CACHE_DIR", str(tmp_path / "data" / "crops"))
    monkeypatch.setenv("PLATE_SAMPLES_DIR", str(BUILTIN_DIR))

    db_path = tmp_path / "data" / "plate.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((BUILTIN_DIR / "manifest.json").read_text(encoding="utf-8"))

    # Build the OLD schema exactly as the pre-upgrade release created it.
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE samples (
            sample_no INTEGER PRIMARY KEY,
            filename TEXT NOT NULL UNIQUE,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            sha256 TEXT NOT NULL
        );
        CREATE TABLE sample_annotations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sample_no INTEGER NOT NULL REFERENCES samples(sample_no),
            label TEXT NOT NULL, x1 INTEGER NOT NULL, y1 INTEGER NOT NULL,
            x2 INTEGER NOT NULL, y2 INTEGER NOT NULL, revision INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE rounds (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            seed TEXT NOT NULL, crop_width INTEGER NOT NULL, crop_height INTEGER NOT NULL,
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
            annotation_rev INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO meta(key, value) VALUES ('annotation_rev', '0');
        CREATE TABLE corrections (
            correction_id TEXT PRIMARY KEY, expected_rev INTEGER NOT NULL,
            new_rev INTEGER NOT NULL, payload TEXT NOT NULL, result TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
        );
        CREATE TABLE round_annotations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            round_id INTEGER NOT NULL REFERENCES rounds(id) ON DELETE CASCADE,
            sample_no INTEGER NOT NULL, label TEXT NOT NULL,
            x1 INTEGER NOT NULL, y1 INTEGER NOT NULL, x2 INTEGER NOT NULL, y2 INTEGER NOT NULL
        );
        """
    )
    for entry in manifest["samples"]:
        conn.execute(
            "INSERT INTO samples(sample_no, filename, width, height, sha256) "
            "VALUES (?, ?, ?, ?, ?)",
            (entry["sample_no"], entry["file"], entry["width"], entry["height"], entry["sha256"]),
        )
    conn.execute(
        "INSERT INTO rounds(id, name, seed, crop_width, crop_height, annotation_rev) "
        "VALUES (1, 'legacy', '42', 320, 240, 0)"
    )
    # Place a distinctive frozen box inside the deterministic crop for
    # (seed=42, sample 6, 320x240) so projection must surface it.
    from app.sampling import crop_origin

    cx, cy = crop_origin("42", 6, 960, 640, 320, 240)
    conn.execute(
        "INSERT INTO round_annotations(round_id, sample_no, label, x1, y1, x2, y2) "
        "VALUES (1, 6, 'legacy-mark', ?, ?, ?, ?)",
        (cx + 20, cy + 20, cx + 120, cy + 80),
    )
    conn.commit()
    conn.close()

    import app.main as main_module

    main_module = importlib.reload(main_module)
    with TestClient(main_module.app) as app_client:
        record = app_client.get("/rounds/legacy")
        assert record.status_code == 200, record.text
        # The upgrade backfilled the 12 samples that existed before intake.
        assert record.json()["sample_count"] == 12
        snapshot = app_client.get("/rounds/legacy/snapshot").json()
        assert [s["sample_no"] for s in snapshot["samples"]] == list(range(1, 13))

        fetched = app_client.get("/rounds/legacy/samples/6").json()
        labels = [b["label"] for b in fetched["annotations"]]
        assert "legacy-mark" in labels
        assert fetched["annotation_revision"] == 0
        # Live catalogue sample 6 has no annotations in this synthetic old DB;
        # the old round nevertheless serves its own frozen box.
        assert app_client.get("/samples/6").json()["annotations"] == []

        # New intake after upgrade gets 13 and is invisible to the legacy round.
        resp = post_batch(
            app_client, "UPGRADE-BATCH",
            [("up.png", builtin_png(1))], [{"boxes": []}],
        )
        assert resp.status_code == 201, resp.text
        assert resp.json()["samples"][0]["sample_no"] == 13
        assert app_client.get("/rounds/legacy/samples/13").status_code == 404
        assert app_client.get("/rounds/legacy").json()["sample_count"] == 12


# ---------------------------------------------------------------------------
# OpenAPI / docs
# ---------------------------------------------------------------------------


def test_docs_and_openapi_describe_intake(client):
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert "/batches" in schema["paths"]
    post = schema["paths"]["/batches"]["post"]
    assert post["tags"] == ["intake"]
    # multipart form with the images file array is declared
    request_body = post["requestBody"]["content"]
    assert "multipart/form-data" in request_body
