"""Batch intake: strict validation of uploaded board images and defect boxes.

The intake API accepts one production-line batch (``batch_no``) as a multipart
form: N PNG files of exactly the built-in sample size (960x640) plus a parallel
JSON ``items`` array with the original-coordinate defect boxes per image.

All validation happens *before* any catalogue write or file publication, so a
bad image or an out-of-bounds box rejects the whole batch and leaves the
catalogue directory untouched.  The Store then commits the catalogue rows and
publishes the image files inside one SQLite write transaction (with files
written atomically via temp + rename).

A batch's content fingerprint covers the ordered uploaded image byte hashes and
the normalised box lists.  Re-uploading the identical payload for a known
``batch_no`` replays the original sample numbers; any content difference is a
conflict.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from typing import Any

from PIL import Image, UnidentifiedImageError

from .models import IntakeItemSpec

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

#: Hard caps for one intake request (conservative demo constants).
MAX_INTAKE_ITEMS = 64
MAX_IMAGE_BYTES = 24 * 1024 * 1024
MAX_COORDINATE = 1_000_000


class IntakeValidationError(ValueError):
    """Any client-side intake problem; mapped to a 4xx API error."""

    def __init__(self, code: str, message: str, details: list[dict[str, Any]] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details


@dataclass(frozen=True)
class ValidatedItem:
    """One fully validated intake image, ready for the Store transaction."""

    data: bytes
    sha256: str
    width: int
    height: int
    boxes: list[dict[str, Any]]


def validate_image_bytes(
    data: bytes, expected_width: int, expected_height: int, index: int
) -> tuple[int, int, str]:
    """Decode one upload and enforce PNG identity and the reference size.

    Returns ``(width, height, sha256_of_raw_bytes)``.  Every failure raises
    :class:`IntakeValidationError` with code ``bad_image``.
    """
    if not data:
        raise IntakeValidationError(
            "bad_image", f"image #{index}: uploaded file is empty",
            [{"image_index": index, "reason": "empty"}],
        )
    if len(data) > MAX_IMAGE_BYTES:
        raise IntakeValidationError(
            "bad_image",
            f"image #{index}: {len(data)} bytes exceeds the {MAX_IMAGE_BYTES} byte limit",
            [{"image_index": index, "bytes": len(data), "limit": MAX_IMAGE_BYTES}],
        )
    if not data.startswith(PNG_SIGNATURE):
        raise IntakeValidationError(
            "bad_image",
            f"image #{index}: not a PNG file (missing PNG signature)",
            [{"image_index": index, "reason": "not_png"}],
        )
    try:
        with Image.open(io.BytesIO(data)) as image:
            # force a full decode so truncated/corrupt payloads fail here
            image.load()
            image_format = image.format
            width, height = image.size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise IntakeValidationError(
            "bad_image", f"image #{index}: cannot decode PNG: {exc}",
            [{"image_index": index, "reason": "undecodable", "error": str(exc)}],
        ) from exc
    if image_format != "PNG":
        raise IntakeValidationError(
            "bad_image",
            f"image #{index}: decoded format is {image_format!r}, expected PNG",
            [{"image_index": index, "format": image_format}],
        )
    if (width, height) != (expected_width, expected_height):
        raise IntakeValidationError(
            "bad_image",
            f"image #{index}: size {width}x{height} does not match the built-in "
            f"sample size {expected_width}x{expected_height}",
            [
                {"image_index": index, "width": width, "height": height,
                 "expected_width": expected_width, "expected_height": expected_height},
            ],
        )
    return width, height, hashlib.sha256(data).hexdigest()


def validate_boxes(
    boxes: list[dict[str, Any]], width: int, height: int, image_index: int
) -> list[dict[str, Any]]:
    """Validate and normalise one image's boxes against its pixel dimensions.

    Coordinates are half-open pixel boxes ``[x1, x2) x [y1, y2)`` with
    ``x2/y2`` as exclusive upper bounds, exactly like the correction API.
    """
    normalised: list[dict[str, Any]] = []
    for box_index, box in enumerate(boxes):
        label = str(box.get("label", "")).strip()
        if not label:
            raise IntakeValidationError(
                "invalid_annotation",
                f"image #{image_index} box #{box_index}: label must not be blank",
                [{"image_index": image_index, "box_index": box_index, "reason": "empty_label"}],
            )
        if len(label) > 64:
            raise IntakeValidationError(
                "invalid_annotation",
                f"image #{image_index} box #{box_index}: label too long (max 64)",
                [{"image_index": image_index, "box_index": box_index}],
            )
        coords: list[int] = []
        for key in ("x1", "y1", "x2", "y2"):
            value = box.get(key)
            # Pydantic already enforces StrictInt at the API boundary; this guard
            # keeps the helper safe for direct callers/tests.
            if isinstance(value, bool) or not isinstance(value, int):
                raise IntakeValidationError(
                    "invalid_annotation",
                    f"image #{image_index} box #{box_index}: {key} must be an integer",
                    [{"image_index": image_index, "box_index": box_index, "field": key}],
                )
            if abs(value) > MAX_COORDINATE:
                raise IntakeValidationError(
                    "invalid_annotation",
                    f"image #{image_index} box #{box_index}: {key} out of range",
                    [{"image_index": image_index, "box_index": box_index, "field": key}],
                )
            coords.append(value)
        x1, y1, x2, y2 = coords
        if x2 <= x1 or y2 <= y1:
            raise IntakeValidationError(
                "invalid_annotation",
                f"image #{image_index} box #{box_index}: box must have positive area "
                f"(got {x1},{y1},{x2},{y2})",
                [{"image_index": image_index, "box_index": box_index,
                  "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}}],
            )
        if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
            raise IntakeValidationError(
                "invalid_annotation",
                f"image #{image_index} box #{box_index}: box exceeds image bounds "
                f"{width}x{height} (got {x1},{y1},{x2},{y2})",
                [{"image_index": image_index, "box_index": box_index,
                  "image_width": width, "image_height": height,
                  "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}}],
            )
        normalised.append(
            {"label": label, "x1": x1, "y1": y1, "x2": x2, "y2": y2}
        )
    return normalised


def parse_items_json(raw: str | None, image_count: int) -> list[IntakeItemSpec]:
    """Parse the parallel ``items`` JSON form field.

    When omitted, every image is treated as defect-free (empty box list).
    """
    if raw is None or raw.strip() == "":
        return [IntakeItemSpec(boxes=[]) for _ in range(image_count)]
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise IntakeValidationError(
            "invalid_intake", f"items must be a JSON array: {exc}",
            [{"reason": "invalid_json", "error": str(exc)}],
        ) from exc
    if not isinstance(decoded, list):
        raise IntakeValidationError(
            "invalid_intake", "items must be a JSON array parallel to the uploaded images",
            [{"reason": "expected_array"}],
        )
    if len(decoded) != image_count:
        raise IntakeValidationError(
            "invalid_intake",
            f"items has {len(decoded)} entries but {image_count} images were uploaded; "
            "they must be one-to-one",
            [{"items_count": len(decoded), "image_count": image_count}],
        )
    try:
        return [IntakeItemSpec.model_validate(entry) for entry in decoded]
    except Exception as exc:  # pydantic ValidationError
        errors = []
        for err in getattr(exc, "errors", lambda: [])():
            errors.append({"loc": [str(p) for p in err.get("loc", [])], "msg": err.get("msg", "")})
        raise IntakeValidationError(
            "invalid_intake", "items entries failed validation", errors or [{"error": str(exc)}]
        ) from exc


def validate_intake(
    batch_no: str,
    uploads: list[tuple[str, bytes]],
    specs: list[IntakeItemSpec],
    expected_width: int,
    expected_height: int,
) -> list[ValidatedItem]:
    """Run the full pre-commit validation for one batch.

    This is the "校验新图" phase: no catalogue or directory mutation happens,
    so rounds opened and samples fetched concurrently keep serving the old
    catalogue.
    """
    if not uploads:
        raise IntakeValidationError(
            "invalid_intake", "at least one PNG image is required",
            [{"reason": "no_images"}],
        )
    if len(uploads) > MAX_INTAKE_ITEMS:
        raise IntakeValidationError(
            "invalid_intake",
            f"batch contains {len(uploads)} images; limit is {MAX_INTAKE_ITEMS}",
            [{"count": len(uploads), "limit": MAX_INTAKE_ITEMS}],
        )
    if len(specs) != len(uploads):
        raise IntakeValidationError(
            "invalid_intake", "items and images must have the same length",
            [{"items_count": len(specs), "image_count": len(uploads)}],
        )

    validated: list[ValidatedItem] = []
    for index, ((_filename, data), spec) in enumerate(zip(uploads, specs)):
        width, height, sha = validate_image_bytes(
            data, expected_width, expected_height, index
        )
        boxes = validate_boxes(
            [box.model_dump() for box in spec.boxes], width, height, index
        )
        validated.append(
            ValidatedItem(data=data, sha256=sha, width=width, height=height, boxes=boxes)
        )
    return validated


def content_fingerprint(items: list[ValidatedItem]) -> str:
    """Stable sha256 over ordered image byte hashes and normalised boxes."""
    canonical = json.dumps(
        [{"sha256": item.sha256, "boxes": item.boxes} for item in items],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
