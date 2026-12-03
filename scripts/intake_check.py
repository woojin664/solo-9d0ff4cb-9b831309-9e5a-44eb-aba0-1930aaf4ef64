"""Live end-to-end check for the batch intake API against a running server.

Covers, over real HTTP:
  * health / /docs / openapi;
  * a bad (non-PNG / truncated / wrong-size) image rejects the whole batch and
    leaves the catalogue and batch list unchanged;
  * an out-of-bounds box rejects the whole batch (no sample numbers consumed);
  * a valid 3-image batch returns the next sample numbers;
  * identical re-upload of the same batch_no replays the same numbers (200,
    replayed=true); changed content -> 409 batch_conflict;
  * a round opened BEFORE intake stays on the old range and 404s the new nos;
    a round opened AFTER intake sees the new samples and matching image hash;
  * a round opened WHILE a large batch upload is still stalled mid-body (the
    server has not started validating/committing) sees the pre-batch range;
  * the atomic invariant: every round sees either the whole pre or whole post
    catalogue, never a partial batch.

Usage:
    python scripts/intake_check.py http://127.0.0.1:8000
"""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import sys
import time
import uuid
from pathlib import Path

import httpx
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.sampling import crop_origin  # noqa: E402

SAMPLES_DIR = ROOT / "samples"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def noisy_png(width: int = 960, height: int = 640, seed: int = 0) -> bytes:
    """Incompressible-ish valid PNG used to widen the upload window."""
    image = Image.effect_noise((width, height), 90 + seed).convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=1)
    return buffer.getvalue()


def build_multipart(
    boundary: str,
    batch_no: str,
    items_json: str,
    files: list[tuple[str, str, bytes, str]],
) -> bytes:
    """files: (field_name, filename, bytes, content_type)."""
    chunks: list[bytes] = []

    def add(text: str) -> None:
        chunks.append(text.encode("utf-8"))

    add(f"--{boundary}\r\n")
    add(f'Content-Disposition: form-data; name="batch_no"\r\n\r\n{batch_no}\r\n')
    add(f"--{boundary}\r\n")
    add(
        'Content-Disposition: form-data; name="items"\r\n'
        "Content-Type: application/json\r\n\r\n"
        f"{items_json}\r\n"
    )
    for field, filename, data, ctype in files:
        add(f"--{boundary}\r\n")
        add(
            f'Content-Disposition: form-data; name="{field}"; '
            f'filename="{filename}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n"
        )
        chunks.append(data)
        add("\r\n")
    add(f"--{boundary}--\r\n")
    return b"".join(chunks)


def main(base: str) -> int:
    failures: list[str] = []
    run = time.strftime("%H%M%S") + "-" + uuid.uuid4().hex[:6]
    print(f"[intake-check] run id = {run} against {base}")

    with httpx.Client(base_url=base, timeout=60.0) as client:

        def check(name: str, cond: bool, detail: str = "") -> None:
            print(("PASS " if cond else "FAIL ") + name + (f" — {detail}" if detail and not cond else ""))
            if not cond:
                failures.append(name)

        health = client.get("/health")
        check("health 200", health.status_code == 200, health.text)
        check("/docs 200", client.get("/docs").status_code == 200)
        spec = client.get("/openapi.json").json()
        check("openapi declares POST /batches", "/batches" in spec["paths"])

        n0 = len(client.get("/samples").json()["samples"])
        check(f"baseline catalogue has {n0} samples", n0 >= 12)

        before_name = f"before-{run}"
        r = client.post(
            "/rounds",
            json={"name": before_name, "seed": 20241203,
                  "crop_width": 320, "crop_height": 240},
        )
        check("round before intake opened", r.status_code == 201, r.text)
        check("before round range == baseline",
              r.json().get("sample_count") == n0, r.text)

        good1 = (SAMPLES_DIR / "sample_0001.png").read_bytes()
        good2 = (SAMPLES_DIR / "sample_0002.png").read_bytes()
        good3 = (SAMPLES_DIR / "sample_0003.png").read_bytes()

        # -- Bad image: one valid + one non-PNG -> whole batch rejected ------
        bad_batch = f"bad-img-{run}"
        r = client.post(
            "/batches",
            data={
                "batch_no": bad_batch,
                "items": json.dumps([{"boxes": []}, {"boxes": [
                    {"label": "pit", "x1": 10, "y1": 10, "x2": 50, "y2": 50}]}]),
            },
            files=[
                ("images", ("good.png", good1, "image/png")),
                ("images", ("corrupt.png", b"not a png payload at all", "image/png")),
            ],
        )
        check("bad image -> 422 bad_image",
              r.status_code == 422 and r.json().get("code") == "bad_image", r.text)
        check("catalogue unchanged after bad image",
              len(client.get("/samples").json()["samples"]) == n0)
        check("bad batch not recorded",
              client.get(f"/batches/{bad_batch}").status_code == 404)

        # -- Truncated PNG and wrong-size PNG also roll back ---------------
        r = client.post(
            "/batches",
            data={"batch_no": f"trunc-{run}", "items": json.dumps([{"boxes": []}])},
            files=[("images", ("trunc.png", good1[: len(good1) // 2], "image/png"))],
        )
        check("truncated PNG -> 422 bad_image",
              r.status_code == 422 and r.json().get("code") == "bad_image", r.text)

        tiny = noisy_png(120, 80, seed=1)
        r = client.post(
            "/batches",
            data={"batch_no": f"size-{run}", "items": json.dumps([{"boxes": []}])},
            files=[("images", ("tiny.png", tiny, "image/png"))],
        )
        check("wrong-size PNG -> 422 bad_image",
              r.status_code == 422 and r.json().get("code") == "bad_image", r.text)
        check("catalogue still unchanged after image failures",
              len(client.get("/samples").json()["samples"]) == n0)

        # -- Out-of-bounds box rolls back the whole batch -------------------
        bad_box_batch = f"bad-box-{run}"
        r = client.post(
            "/batches",
            data={
                "batch_no": bad_box_batch,
                "items": json.dumps([
                    {"boxes": [{"label": "scratch", "x1": 10, "y1": 10,
                                "x2": 100, "y2": 80}]},
                    {"boxes": [{"label": "pit", "x1": 900, "y1": 600,
                                "x2": 961, "y2": 640}]},  # x2 past 960
                ]),
            },
            files=[
                ("images", ("ok1.png", good1, "image/png")),
                ("images", ("ok2.png", good2, "image/png")),
            ],
        )
        check("out-of-bounds box -> 422 invalid_annotation",
              r.status_code == 422 and r.json().get("code") == "invalid_annotation",
              r.text)
        check("catalogue unchanged after bad boxes",
              len(client.get("/samples").json()["samples"]) == n0)

        # -- Valid batch: 3 images, one defect-free -------------------------
        live_batch = f"live-{run}"
        # The post-intake demo round uses seed 20241203 / 320x240; place the
        # first box so it necessarily intersects that round's deterministic crop.
        cover_cx, cover_cy = crop_origin("20241203", n0 + 1, 960, 640, 320, 240)
        cover_box = {
            "label": "scratch",
            "x1": max(0, cover_cx - 4),
            "y1": max(0, cover_cy - 4),
            "x2": min(960, cover_cx + 320 + 4),
            "y2": min(640, cover_cy + 240 + 4),
        }
        items = [
            {"boxes": [cover_box]},
            {"boxes": [{"label": "pit", "x1": 500, "y1": 400,
                        "x2": 540, "y2": 440}]},
            {"boxes": []},
        ]
        r = client.post(
            "/batches",
            data={"batch_no": live_batch, "items": json.dumps(items)},
            files=[
                ("images", ("line-1.png", good1, "image/png")),
                ("images", ("line-2.png", good2, "image/png")),
                ("images", ("line-3.png", good3, "image/png")),
            ],
        )
        check("valid batch -> 201", r.status_code == 201, r.text)
        live_body = r.json()
        new_nos = [s["sample_no"] for s in live_body["samples"]]
        expected_nos = [n0 + 1, n0 + 2, n0 + 3]
        check("returned sample numbers continue the catalogue",
              new_nos == expected_nos, f"{new_nos} != {expected_nos}")
        check("returned image sha matches upload bytes",
              [s["sha256"] for s in live_body["samples"]]
              == [sha256(good1), sha256(good2), sha256(good3)])
        check("defect-free item reported with 0 boxes",
              live_body["samples"][2]["box_count"] == 0)

        # -- Idempotent exact replay ---------------------------------------
        r2 = client.post(
            "/batches",
            data={"batch_no": live_batch, "items": json.dumps(items)},
            files=[
                ("images", ("line-1.png", good1, "image/png")),
                ("images", ("line-2.png", good2, "image/png")),
                ("images", ("line-3.png", good3, "image/png")),
            ],
        )
        check("identical re-upload -> 200 replay",
              r2.status_code == 200 and r2.json().get("replayed") is True, r2.text)
        check("replay reuses the same sample numbers",
              [s["sample_no"] for s in r2.json()["samples"]] == expected_nos)

        # -- Same batch number, changed content -> conflict -----------------
        changed_items = [
            {"boxes": [{**cover_box, "label": "crack"}]},  # annotation changed
            {"boxes": [{"label": "pit", "x1": 500, "y1": 400,
                        "x2": 540, "y2": 440}]},
            {"boxes": []},
        ]
        r = client.post(
            "/batches",
            data={"batch_no": live_batch, "items": json.dumps(changed_items)},
            files=[
                ("images", ("line-1.png", good1, "image/png")),
                ("images", ("line-2.png", good2, "image/png")),
                ("images", ("line-3.png", good3, "image/png")),
            ],
        )
        check("same batch_no changed content -> 409 batch_conflict",
              r.status_code == 409 and r.json().get("code") == "batch_conflict", r.text)
        check("conflict did not grow the catalogue",
              len(client.get("/samples").json()["samples"]) == n0 + 3)

        # -- Pre-intake round frozen on the old range -----------------------
        before_detail = client.get(f"/rounds/{before_name}").json()
        check("pre-intake round still has old sample_count",
              before_detail["sample_count"] == n0, str(before_detail))
        snap_before = client.get(f"/rounds/{before_name}/snapshot").json()
        check("pre-intake snapshot lists exactly old range",
              [s["sample_no"] for s in snap_before["samples"]] == list(range(1, n0 + 1)))
        r = client.get(f"/rounds/{before_name}/samples/{expected_nos[0]}")
        check("pre-intake round cannot fetch new sample",
              r.status_code == 404 and r.json()["code"] == "sample_not_found", r.text)

        # -- Post-intake round serves the new images + boxes ---------------
        after_name = f"after-{run}"
        r = client.post(
            "/rounds",
            json={"name": after_name, "seed": 20241203,
                  "crop_width": 320, "crop_height": 240},
        )
        check("round after intake opened", r.status_code == 201, r.text)
        check("post-intake round sees extended range",
              r.json().get("sample_count") == n0 + 3, r.text)
        fetched = client.get(f"/rounds/{after_name}/samples/{expected_nos[0]}").json()
        check("post-intake round serves new sample with box",
              fetched["sample_no"] == expected_nos[0] and len(fetched["annotations"]) >= 1,
              json.dumps(fetched.get("annotations")))
        crop_image = client.get(f"/rounds/{after_name}/samples/{expected_nos[0]}/image").content
        check("new sample crop endpoint is a PNG",
              crop_image[:8] == b"\x89PNG\r\n\x1a\n" and len(crop_image) > 100)
        original = client.get(f"/samples/{expected_nos[0]}/image").content
        check("new original image bytes match upload", original == good1)

        # -- Round opened DURING a stalled upload (real socket interleaving) -
        during_batch = f"during-{run}"
        k = 8
        big_files = [
            ("images", f"noise-{i}.png", noisy_png(seed=i), "image/png")
            for i in range(k)
        ]
        big_body = build_multipart(
            boundary=f"plateboundary{run}",
            batch_no=during_batch,
            items_json=json.dumps([{"boxes": []} for _ in range(k)]),
            files=big_files,
        )
        n_mid = len(client.get("/samples").json()["samples"])
        check("state before stalled batch", n_mid == n0 + 3, str(n_mid))

        host = base.split("//", 1)[1].split("/", 1)[0]
        host_name, port_text = host.split(":", 1)
        port = int(port_text)
        conn = http.client.HTTPConnection(host_name, port, timeout=30)
        conn.putrequest("POST", "/batches")
        conn.putheader("Content-Type", f"multipart/form-data; boundary=plateboundary{run}")
        conn.putheader("Content-Length", str(len(big_body)))
        conn.endheaders()
        cut = len(big_body) // 2
        conn.send(big_body[:cut])
        time.sleep(0.2)  # let the server settle into waiting for the body

        during_name = f"during-{run}"
        r = client.post(
            "/rounds",
            json={"name": during_name, "seed": 99,
                  "crop_width": 320, "crop_height": 240},
        )
        check("round opened during import -> 201", r.status_code == 201, r.text)
        check("during-import round sees PRE-batch range (atomic visibility)",
              r.json().get("sample_count") == n_mid, r.text)
        r = client.get(f"/rounds/{during_name}/samples/{n_mid + 1}")
        check("during-import round cannot see not-yet-committed sample",
              r.status_code == 404, r.text)
        # Sampling an existing sample concurrently still works.
        check("sampling existing sample during import works",
              client.get(f"/rounds/{during_name}/samples/1").status_code == 200)

        # Finish the upload and read the intake response.
        conn.send(big_body[cut:])
        resp = conn.getresponse()
        intake_raw = resp.read()
        conn.close()
        try:
            during_result = json.loads(intake_raw.decode("utf-8"))
            during_status = resp.status
        except Exception:
            during_result = {}
            during_status = resp.status
        check("stalled batch completes 201", during_status == 201,
              f"status={during_status} body={intake_raw[:200]!r}")
        during_nos = [s["sample_no"] for s in during_result.get("samples", [])]
        check("stalled batch assigned the next k numbers",
              during_nos == list(range(n_mid + 1, n_mid + 1 + k)), str(during_nos))

        # The round that opened mid-import is still frozen on the pre range.
        check("mid-import round stays on pre range after commit",
              client.get(f"/rounds/{during_name}").json()["sample_count"] == n_mid)
        check("mid-import round still 404s the new numbers",
              client.get(f"/rounds/{during_name}/samples/{n_mid + 1}").status_code == 404)
        after_during_name = f"after-during-{run}"
        r = client.post(
            "/rounds",
            json={"name": after_during_name, "seed": 100,
                  "crop_width": 320, "crop_height": 240},
        )
        check("round after stalled batch sees all samples",
              r.status_code == 201 and r.json()["sample_count"] == n_mid + k, r.text)
        check("post-stall round can fetch a stalled-batch sample",
              client.get(f"/rounds/{after_during_name}/samples/{n_mid + 1}").status_code == 200)

    print()
    print(f"[intake-check] state run={run} before_round={before_name} "
          f"after_round={after_name} during_round={during_name} "
          f"live_batch={live_batch} during_batch={during_batch}")
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print("all intake live checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"))
