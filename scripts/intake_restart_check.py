"""Post-restart verification for batch intake persistence and round ranges.

Against a running server (typically after ``uvicorn`` restart with the same
``plate-data`` volume), it checks every recorded batch's images are still
fetchable by their original sample numbers with matching bytes, and every round
still serves exactly the sample range it froze at opening.

Usage:
    python scripts/intake_restart_check.py http://127.0.0.1:8000
"""

from __future__ import annotations

import hashlib
import io
import sys

import httpx
from PIL import Image


def main(base: str) -> int:
    failures: list[str] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        print(("PASS " if cond else "FAIL ") + name + (f" — {detail}" if detail and not cond else ""))
        if not cond:
            failures.append(name)

    with httpx.Client(base_url=base, timeout=30.0) as client:
        health = client.get("/health").json()
        check("health ok after restart", health.get("status") == "ok", str(health))
        catalogue = client.get("/samples").json()["samples"]
        max_no = max(int(s["sample_no"]) for s in catalogue)
        check(f"catalogue survived with {len(catalogue)} samples (max {max_no})",
              len(catalogue) >= 12)

        # 1) Every batch record's images are reachable by original numbers and
        #    the served bytes hash to the recorded sha256 and decode as PNG.
        batches = client.get("/batches").json()["batches"]
        check("at least one batch recorded", len(batches) >= 1, f"{len(batches)} batches")
        total_items = 0
        for batch in batches:
            record = client.get(f"/batches/{batch['batch_no']}").json()
            for item in record["samples"]:
                total_items += 1
                no = item["sample_no"]
                image_resp = client.get(f"/samples/{no}/image")
                ok_status = image_resp.status_code == 200
                digest = hashlib.sha256(image_resp.content).hexdigest() if ok_status else ""
                ok_hash = digest == item["sha256"]
                ok_png = False
                dims = None
                if ok_status and image_resp.content[:8] == b"\x89PNG\r\n\x1a\n":
                    try:
                        with Image.open(io.BytesIO(image_resp.content)) as im:
                            im.load()
                            dims = im.size
                        ok_png = dims == (item["width"], item["height"])
                    except Exception as exc:  # noqa: BLE001
                        ok_png = False
                        dims = f"decode error: {exc}"
                check(
                    f"batch {record['batch_no']} sample {no} retrievable",
                    ok_status and ok_hash and ok_png,
                    f"status={image_resp.status_code} hash_match={ok_hash} dims={dims}",
                )
        check("all batch items verified", total_items > 0, f"items={total_items}")

        # 2) Every round's frozen range is intact after restart: detail count
        #    equals snapshot length, every frozen sample fetches, and a sample
        #    outside the frozen range is refused even if it exists live.
        rounds = client.get("/rounds").json()["rounds"]
        check("rounds survived restart", len(rounds) >= 1, f"{len(rounds)} rounds")
        for round_out in rounds:
            name = round_out["name"]
            detail = client.get(f"/rounds/{name}").json()
            snapshot = client.get(f"/rounds/{name}/snapshot").json()
            frozen_nos = [int(s["sample_no"]) for s in snapshot["samples"]]
            check(
                f"round {name}: detail count == snapshot length",
                detail["sample_count"] == len(frozen_nos) == round_out["sample_count"],
                f"detail={detail['sample_count']} snapshot={len(frozen_nos)}",
            )
            fetch_ok = True
            for no in frozen_nos:
                resp = client.get(f"/rounds/{name}/samples/{no}")
                if resp.status_code != 200:
                    fetch_ok = False
                    check(f"round {name} fetch sample {no}", False, resp.text[:200])
                    break
                body = resp.json()
                if body["annotation_revision"] != detail["annotation_revision"]:
                    fetch_ok = False
                    check(f"round {name} sample {no} revision frozen", False,
                          f"{body['annotation_revision']} != {detail['annotation_revision']}")
                    break
            check(f"round {name}: all {len(frozen_nos)} frozen samples serve", fetch_ok)

            batch_resp = client.post(
                f"/rounds/{name}/batch", json={"sample_nos": frozen_nos}
            )
            check(f"round {name}: batch fetch of full frozen range",
                  batch_resp.status_code == 200
                  and len(batch_resp.json()["samples"]) == len(frozen_nos),
                  batch_resp.text[:200])

            if max_no not in frozen_nos:
                outside = client.get(f"/rounds/{name}/samples/{max_no}")
                check(
                    f"round {name}: newer sample {max_no} stays outside frozen range",
                    outside.status_code == 404
                    and outside.json().get("code") == "sample_not_found",
                    f"status={outside.status_code}",
                )

    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        return 1
    print(f"restart persistence checks passed ({len(batches)} batches, "
          f"{len(rounds)} rounds)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"))
