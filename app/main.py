"""FastAPI application: deterministic sample re-fetch for plate-defect training."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response

from .db import ConflictError, Round, Store
from .intake import (
    IntakeValidationError,
    content_fingerprint,
    parse_items_json,
    validate_intake,
)
from .models import (
    BatchIntakeOut,
    BatchListOut,
    BatchOut,
    BatchRecordOut,
    BatchRequest,
    CorrectionOut,
    CorrectionRequest,
    CropOut,
    ErrorBody,
    HealthOut,
    IntakeSampleOut,
    RoundCreate,
    RoundListOut,
    RoundOut,
    SampleOut,
)
from .rendering import CropRenderer, render_with_overlay
from .sampling import crop_origin, project_boxes

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = Path(os.environ.get("PLATE_SAMPLES_DIR", BASE_DIR / "samples"))
DATA_DIR = Path(os.environ.get("PLATE_DATA_DIR", BASE_DIR / "data"))
DB_PATH = Path(os.environ.get("PLATE_DB_PATH", DATA_DIR / "plate.db"))
CACHE_DIR = Path(os.environ.get("PLATE_CACHE_DIR", DATA_DIR / "crops"))
MANIFEST_PATH = SAMPLES_DIR / "manifest.json"

store = Store(DB_PATH)
renderer = CropRenderer(CACHE_DIR)


def load_manifest() -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def reference_image_size() -> tuple[int, int]:
    """The dimension every intake PNG must match (the built-in sample size)."""
    manifest = load_manifest()
    return int(manifest["width"]), int(manifest["height"])


def sample_file_path(sample: dict[str, Any]) -> Path:
    """Resolve a catalogue/frozen-sample row to its on-disk PNG.

    Built-in images live under ``PLATE_SAMPLES_DIR`` (baked into the image);
    batch-ingested images live under the persistent data directory's
    ``ingested/`` folder (the ``plate-data`` volume in Compose).
    """
    if sample.get("source") == "ingested":
        return store.ingested_dir / str(sample["filename"])
    return SAMPLES_DIR / str(sample["filename"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    store.init()
    if MANIFEST_PATH.exists():
        store.replace_catalogue(load_manifest())
    yield


app = FastAPI(
    title="Plate Defect Sample API",
    version="1.1.0",
    description=(
        "按轮号 + 样本号确定性复取训练样本，并支持产线批量收样（POST /batches）。\n\n"
        "开轮时固定随机种子、裁剪尺寸和**当时整套样本范围与标注**；裁剪原点仅由 "
        "(seed, 样本号) 决定，与批次切分、顺序、并发和重启无关。\n\n"
        "批量收样：multipart 上传批号、与内置样图同尺寸 (960x640) 的 PNG 和每张图的"
        "原图坐标缺陷框（无缺陷传空 boxes）。坏图或越界框整批退回、目录不变；同批号"
        "原样重传沿用样本号，内容变化返回 409 冲突。入库事务对开轮原子可见：入库前开的"
        "轮次永远只看入库前的样本范围。\n\n"
        "在 /docs 演示：先 POST /rounds 开轮（入库前），再 POST /batches 入库，"
        "然后再 POST /rounds 开新一轮对比。预览图：/rounds/{round}/samples/{n}/preview。"
    ),
    lifespan=lifespan,
)


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------


class APIError(Exception):
    def __init__(self, status: int, code: str, message: str, details=None):
        self.status = status
        self.code = code
        self.message = message
        self.details = details


@app.exception_handler(APIError)
async def api_error_handler(_: Request, exc: APIError):
    return JSONResponse(
        status_code=exc.status,
        content=ErrorBody(
            code=exc.code, message=exc.message, details=exc.details
        ).model_dump(),
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError):
    details = [
        {"loc": list(err.get("loc", [])), "msg": err.get("msg", "")}
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content=ErrorBody(
            code="validation_error",
            message="request validation failed",
            details=details,
        ).model_dump(),
    )


ROUND_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def get_round_or_404(name: str) -> Round:
    if not ROUND_NAME_RE.match(name):
        raise APIError(404, "round_not_found", f"round {name!r} does not exist")
    round_ = store.get_round(name)
    if round_ is None:
        raise APIError(404, "round_not_found", f"round {name!r} does not exist")
    return round_


def annotation_revision() -> int:
    return store.annotation_revision()


class LocatedSample:
    """Everything needed to answer one (round, sample) fetch, resolved once."""

    __slots__ = (
        "sample",
        "crop_x",
        "crop_y",
        "annotations",
        "projected",
        "dropped",
        "path",
    )

    def __init__(self, round_: Round, sample_no: int) -> None:
        # Resolve the image from the round's FROZEN sample range, never the live
        # catalogue: a round opened before a batch intake must not be able to
        # fetch samples that did not exist at its opening (and vice versa).
        sample = store.get_round_sample(round_.id, sample_no)
        if sample is None:
            raise APIError(
                404,
                "sample_not_found",
                f"sample {sample_no} is not in round {round_.name!r}'s frozen range",
            )
        width, height = int(sample["width"]), int(sample["height"])
        if round_.crop_width > width or round_.crop_height > height:
            raise APIError(
                422,
                "invalid_crop",
                f"round crop {round_.crop_width}x{round_.crop_height} "
                f"exceeds sample {sample_no} size {width}x{height}",
            )
        crop_x, crop_y = crop_origin(
            round_.seed,
            sample_no,
            width,
            height,
            round_.crop_width,
            round_.crop_height,
        )
        # Always the frozen round snapshot, never the live catalogue, so old
        # rounds keep serving their opening-time annotations long afterwards.
        annotations = store.get_round_annotations(round_.id, sample_no)
        self.sample = sample
        self.crop_x = crop_x
        self.crop_y = crop_y
        self.annotations = annotations
        self.projected, self.dropped = project_boxes(
            annotations,
            crop_x,
            crop_y,
            round_.crop_width,
            round_.crop_height,
            width,
            height,
        )
        self.path = renderer.render(
            sample_file_path(sample),
            crop_x,
            crop_y,
            round_.crop_width,
            round_.crop_height,
        )


# --------------------------------------------------------------------------
# Ops / catalogue
# --------------------------------------------------------------------------


@app.get("/health", response_model=HealthOut, tags=["ops"])
def health() -> HealthOut:
    return HealthOut(
        status="ok",
        samples=len(store.list_samples()),
        rounds=len(store.list_rounds()),
        batches=len(store.list_batches()),
        annotation_revision=annotation_revision(),
    )


@app.get("/revision", response_model=dict, tags=["corrections"], summary="当前标注修订号")
def revision() -> dict[str, int]:
    return {"annotation_revision": annotation_revision()}


@app.get("/samples", tags=["catalogue"], summary="内置样图目录（当前标注）")
def list_samples() -> dict[str, Any]:
    return {
        "annotation_revision": annotation_revision(),
        "samples": [
            {
                "sample_no": int(s["sample_no"]),
                "file": s["filename"],
                "width": int(s["width"]),
                "height": int(s["height"]),
                "sha256": s["sha256"],
            }
            for s in store.list_samples()
        ],
    }


@app.get("/samples/{sample_no}", tags=["catalogue"], summary="单张样图及其当前标注")
def get_sample(sample_no: int) -> dict[str, Any]:
    sample = store.get_sample(sample_no)
    if sample is None:
        raise APIError(404, "sample_not_found", f"sample {sample_no} does not exist")
    return {
        "sample_no": sample_no,
        "file": sample["filename"],
        "width": int(sample["width"]),
        "height": int(sample["height"]),
        "sha256": sample["sha256"],
        "annotation_revision": annotation_revision(),
        "annotations": store.get_annotations(sample_no),
    }


@app.get("/samples/{sample_no}/image", tags=["catalogue"], summary="原始样图 PNG（内置或批量入库）")
def get_original_image(sample_no: int) -> FileResponse:
    sample = store.get_sample(sample_no)
    if sample is None:
        raise APIError(404, "sample_not_found", f"sample {sample_no} does not exist")
    return FileResponse(
        sample_file_path(sample),
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


# --------------------------------------------------------------------------
# Rounds
# --------------------------------------------------------------------------


@app.post(
    "/rounds",
    response_model=RoundOut,
    status_code=201,
    tags=["rounds"],
    summary="开轮：固定随机种子、裁剪尺寸，并快照整套标注",
)
def create_round(payload: RoundCreate) -> RoundOut:
    samples = store.list_samples()
    if not samples:
        raise APIError(409, "no_samples", "the sample catalogue is empty")
    for row in samples:
        if payload.crop_width > row["width"] or payload.crop_height > row["height"]:
            raise APIError(
                422,
                "invalid_crop",
                f"crop {payload.crop_width}x{payload.crop_height} exceeds sample "
                f"{row['sample_no']} size {row['width']}x{row['height']}",
            )
    try:
        round_ = store.create_round(
            payload.name, str(payload.seed), payload.crop_width, payload.crop_height
        )
    except ConflictError as exc:
        raise APIError(409, "round_exists", str(exc)) from exc
    return _round_out(round_)


def _round_out(round_: Round) -> RoundOut:
    frozen = store.list_round_samples(round_.id)
    annotations = store.list_round_annotations(round_.id)
    return RoundOut(
        name=round_.name,
        seed=round_.seed,
        crop_width=round_.crop_width,
        crop_height=round_.crop_height,
        created_at=round_.created_at,
        annotation_revision=round_.annotation_rev,
        annotation_count=len(annotations),
        sample_count=len(frozen),
    )


@app.get("/rounds", response_model=RoundListOut, tags=["rounds"])
def list_rounds() -> RoundListOut:
    return RoundListOut(rounds=[_round_out(r) for r in store.list_rounds()])


@app.get("/rounds/{round_name}", response_model=RoundOut, tags=["rounds"])
def get_round(round_name: str) -> RoundOut:
    return _round_out(get_round_or_404(round_name))


@app.get(
    "/rounds/{round_name}/snapshot",
    tags=["rounds"],
    summary="该轮开轮时冻结的整套样本范围与标注（按样本分组）",
)
def round_snapshot(round_name: str) -> dict[str, Any]:
    round_ = get_round_or_404(round_name)
    grouped: dict[int, list[dict[str, Any]]] = {}
    for a in store.list_round_annotations(round_.id):
        grouped.setdefault(int(a["sample_no"]), []).append(
            {k: a[k] for k in ("label", "x1", "y1", "x2", "y2")}
        )
    # Iterate the FROZEN range, not the live catalogue: samples ingested after
    # the round opened must not appear here (defect-free samples still appear
    # with an empty annotation list).
    frozen = store.list_round_samples(round_.id)
    return {
        "round": round_.name,
        "seed": round_.seed,
        "crop_width": round_.crop_width,
        "crop_height": round_.crop_height,
        "created_at": round_.created_at,
        "annotation_revision": round_.annotation_rev,
        "sample_count": len(frozen),
        "samples": [
            {
                "sample_no": int(s["sample_no"]),
                "file": s["filename"],
                "width": int(s["width"]),
                "height": int(s["height"]),
                "sha256": s["sha256"],
                "annotations": grouped.get(int(s["sample_no"]), []),
            }
            for s in frozen
        ],
    }


# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------


def build_sample(round_: Round, located: LocatedSample, include_base64: bool) -> SampleOut:
    data = located.path.read_bytes()
    sample_no = int(located.sample["sample_no"])
    return SampleOut(
        sample_no=sample_no,
        round=round_.name,
        crop=CropOut(
            x=located.crop_x,
            y=located.crop_y,
            width=round_.crop_width,
            height=round_.crop_height,
        ),
        image_url=f"/rounds/{round_.name}/samples/{sample_no}/image",
        preview_url=f"/rounds/{round_.name}/samples/{sample_no}/preview",
        image_sha256=hashlib.sha256(data).hexdigest(),
        image_base64=(
            base64.b64encode(data).decode("ascii") if include_base64 else None
        ),
        annotations=[dict(b) for b in located.projected],
        dropped_outside=located.dropped,
        annotation_revision=round_.annotation_rev,
    )


@app.get(
    "/rounds/{round_name}/samples/{sample_no}",
    response_model=SampleOut,
    tags=["sampling"],
    summary="按轮号+样本号确定性复取一张裁剪图及其框",
)
def get_sample_for_round(
    round_name: str,
    sample_no: int,
    include_image: Annotated[
        bool, Query(description="为 true 时在 JSON 中内嵌 base64 PNG")
    ] = False,
) -> SampleOut:
    round_ = get_round_or_404(round_name)
    return build_sample(round_, LocatedSample(round_, sample_no), include_image)


@app.post(
    "/rounds/{round_name}/batch",
    response_model=BatchOut,
    tags=["sampling"],
    summary="按样本号批量取图：顺序任意、自动去重、结果按样本号稳定排序",
)
def get_batch(round_name: str, payload: BatchRequest) -> BatchOut:
    round_ = get_round_or_404(round_name)
    unique = sorted(set(payload.sample_nos))
    known = {
        int(s["sample_no"]) for s in store.list_round_samples(round_.id)
    }
    missing = [n for n in unique if n not in known]
    if missing:
        raise APIError(
            404,
            "sample_not_found",
            "sample(s) outside this round's frozen range",
            [{"sample_no": n} for n in missing],
        )
    return BatchOut(
        round=round_.name,
        seed=round_.seed,
        crop_width=round_.crop_width,
        crop_height=round_.crop_height,
        annotation_revision=round_.annotation_rev,
        samples=[
            build_sample(round_, LocatedSample(round_, n), payload.include_image)
            for n in unique
        ],
    )


@app.get(
    "/rounds/{round_name}/samples/{sample_no}/image",
    tags=["sampling"],
    summary="裁剪图 PNG（sha256 与 JSON image_sha256 一致）",
)
def get_sample_image(round_name: str, sample_no: int) -> FileResponse:
    round_ = get_round_or_404(round_name)
    located = LocatedSample(round_, sample_no)
    return FileResponse(
        located.path,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
        filename=f"{round_.name}_sample_{sample_no:04d}.png",
        content_disposition_type="inline",
    )


@app.get(
    "/rounds/{round_name}/samples/{sample_no}/preview",
    tags=["sampling"],
    response_class=Response,
    summary="带框预览图，便于在 /docs 中直接查看",
)
def get_sample_preview(round_name: str, sample_no: int) -> Response:
    round_ = get_round_or_404(round_name)
    located = LocatedSample(round_, sample_no)
    data = render_with_overlay(
        sample_file_path(located.sample),
        located.crop_x,
        located.crop_y,
        round_.crop_width,
        round_.crop_height,
        located.annotations,
        int(located.sample["width"]),
        int(located.sample["height"]),
    )
    return Response(content=data, media_type="image/png")


# --------------------------------------------------------------------------
# Batch intake (production-line board images)
# --------------------------------------------------------------------------


BATCH_NO_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _batch_intake_out(result: dict[str, Any]) -> BatchIntakeOut:
    return BatchIntakeOut(
        batch_no=result["batch_no"],
        replayed=bool(result["replayed"]),
        item_count=len(result["samples"]),
        samples=[IntakeSampleOut(**row) for row in result["samples"]],
        catalogue_sample_count=len(store.list_samples()),
        annotation_revision=annotation_revision(),
    )


@app.post(
    "/batches",
    response_model=BatchIntakeOut,
    status_code=201,
    tags=["intake"],
    summary="批量收样：批号 + 同尺寸 PNG + 各图原图坐标框；坏图/越界整批退回",
)
async def create_batch_intake(
    http_response: Response,
    batch_no: Annotated[
        str,
        Form(
            min_length=1,
            max_length=64,
            pattern=r"^[A-Za-z0-9._-]+$",
            description="批号。同批号、同内容原样重传沿用已返回的样本号；内容有变返回 409",
        ),
    ],
    images: Annotated[
        list[UploadFile],
        File(
            description=(
                "PNG 图像，必须与内置样图同尺寸（manifest 为 960x640），每批 1..64 张；"
                "损坏、非 PNG、尺寸不符都会让整批退回"
            )
        ),
    ],
    items: Annotated[
        str | None,
        Form(
            description=(
                "JSON 数组，与 images 顺序一一对应，每项形如 "
                '{"boxes":[{"label":"scratch","x1":10,"y1":20,"x2":180,"y2":90}]}；'
                "无缺陷图传 {\"boxes\":[]}；整个字段省略时按全部无缺陷处理"
            )
        ),
    ] = None,
) -> BatchIntakeOut:
    # Parsing + full validation happens before any catalogue/file mutation, so
    # rounds opened (and samples fetched) while a large batch is being checked
    # keep seeing the previous catalogue state.
    uploads: list[tuple[str, bytes]] = []
    for index, upload in enumerate(images):
        data = await upload.read()
        uploads.append((upload.filename or f"image_{index:03d}.png", data))

    expected_width, expected_height = reference_image_size()
    try:
        specs = parse_items_json(items, len(images))
        validated = await run_in_threadpool(
            validate_intake, batch_no, uploads, specs, expected_width, expected_height
        )
        fingerprint = content_fingerprint(validated)
        payload_items = [
            {
                "data": item.data,
                "sha256": item.sha256,
                "width": item.width,
                "height": item.height,
                "boxes": item.boxes,
            }
            for item in validated
        ]
        result = await run_in_threadpool(
            store.commit_intake, batch_no, fingerprint, payload_items
        )
    except IntakeValidationError as exc:
        raise APIError(422, exc.code, exc.message, exc.details) from exc
    except ConflictError as exc:
        raise APIError(
            409,
            "batch_conflict",
            f"batch {batch_no!r} already exists with different content; "
            "re-upload the identical payload to reuse its sample numbers",
        ) from exc

    # Exact replay is idempotent: 200 + replayed=true; a fresh intake is 201.
    http_response.status_code = 200 if result["replayed"] else 201
    return _batch_intake_out(result)


@app.get(
    "/batches",
    response_model=BatchListOut,
    tags=["intake"],
    summary="已收样批号列表（含各图样本号）",
)
def list_batches() -> BatchListOut:
    return BatchListOut(batches=[BatchRecordOut(**record) for record in store.list_batches()])


@app.get(
    "/batches/{batch_no}",
    response_model=BatchRecordOut,
    tags=["intake"],
    summary="按批号查询入库结果与每张图的样本号",
)
def get_batch_record(batch_no: str) -> BatchRecordOut:
    if not BATCH_NO_RE.match(batch_no):
        raise APIError(404, "batch_not_found", f"batch {batch_no!r} does not exist")
    record = store.get_batch(batch_no)
    if record is None:
        raise APIError(404, "batch_not_found", f"batch {batch_no!r} does not exist")
    return BatchRecordOut(**record)


# --------------------------------------------------------------------------
# Corrections
# --------------------------------------------------------------------------


@app.post(
    "/corrections",
    response_model=CorrectionOut,
    tags=["corrections"],
    summary="成批更正标注：任一框越界则整批退回；已开轮次的快照不变",
)
def correct(payload: CorrectionRequest) -> CorrectionOut:
    try:
        new_rev, results, replayed = store.correct_annotations(
            payload.correction_id,
            payload.expected_rev,
            [u.model_dump() for u in payload.updates],
        )
    except ConflictError as exc:
        message = str(exc)
        if "revision mismatch" in message:
            raise APIError(
                409,
                "revision_mismatch",
                message,
                [{"annotation_revision": annotation_revision()}],
            ) from exc
        if "already used" in message:
            raise APIError(409, "correction_id_reused", message) from exc
        raise APIError(409, "conflict", message) from exc
    except LookupError as exc:
        raise APIError(404, "sample_not_found", str(exc)) from exc
    except ValueError as exc:
        # Rejected inside BEGIN IMMEDIATE; the rollback left nothing changed.
        raise APIError(422, "invalid_annotation", str(exc)) from exc
    return CorrectionOut(
        correction_id=payload.correction_id,
        revision=new_rev,
        results=results,
        replayed=replayed,
    )
