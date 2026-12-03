# 板材缺陷检测 · 样本确定性复取 API

训练员遇到异常样本时，按 **轮号 + 样本号** 复取当时送进模型的裁剪图和缺陷框。
裁剪位置、框坐标和图像字节在**换序、换批、并发、重启**后都保持一致。

- FastAPI + Pillow，`/docs` 直接演示
- 内置 12 张带框样图（`samples/`，合成板材缺陷：划痕/污渍/凹坑/裂纹）
- **批量收样 `POST /batches`**：产线新拍板材图（批号 + 960×640 PNG + 各图原图坐标框）整批原子入库；坏图/越界框整批退回、目录不变；同批号原样重传沿用样本号，内容有变报冲突
- **开轮即冻结该轮的样本范围与标注**：入库前后开的轮次各自只看到整批入库前或入库后的目录；旧轮次、重启后都按开轮时范围供样
- SQLite 保存样图目录、批号/批次明细、轮次、开轮时的样本范围与标注快照和更正幂等日志
- Docker Compose 一条命令启动

## 快速启动

```bash
docker compose up --build -d
open http://localhost:8000/docs          # 交互式演示
curl -s http://localhost:8000/health
```

数据持久化在具名卷 `plate-data`（SQLite + 裁剪图缓存），`docker compose down`
不会丢数据；`docker compose down -v` 才会清空。

本地不带 Docker 运行：

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## 数据模型与一致性规则

| 概念 | 说明 |
| --- | --- |
| 样图目录 | `samples/manifest.json` 在启动时幂等导入 SQLite；样图文件内容变化时才重新播种标注，训练员的更正不会被重启覆盖。批量收样的新图存放在数据卷 `data/ingested/sample_XXXXXX.png`（`samples.source='ingested'`），不写入镜像内的 `samples/` |
| 批量收样 | `POST /batches`（multipart）一次提交一个批号、1..64 张与内置样图同尺寸（960×640）的 PNG 和与图片一一对应的 `items` JSON 框数组；无缺陷图传 `{"boxes":[]}` 或省略 `items` |
| 整批原子退回 | 所有图片先完整解码、校验 PNG 身份/尺寸，所有框按图像像素校验（整数、正面积、半开区间不越界、标签非空）；任一失败返回 `422`，**不写数据库、不发布任何图片文件**。提交阶段在一个 `BEGIN IMMEDIATE` 事务内分配样本号、写行并以临时文件+原子改名发布图片，失败回滚并清理已写文件，目录保持原样 |
| 批号幂等 / 冲突 | `batches.fingerprint` = 对「按上传顺序的图片字节 sha256 + 归一化框」的 sha256。同批号同内容重传返回 `200 replayed=true` 和原样本号；同批号内容不同返回 `409 batch_conflict`，原批次不动 |
| 样本号 | 新样本号 = 当前 `MAX(sample_no)+1` 起连续分配（内置 12 张 → 首批从 13 开始）；批号→样本号映射持久化在 `batches`/`batch_items`，重启后仍按原编号取图 |
| 开轮 | `POST /rounds` 固定 `seed`、`crop_width`、`crop_height`，并把**当时整套标注**复制进 `round_annotations`，同时把**当时整套样本身份与图像元数据**复制进 `round_samples`（冻结样本范围） |
| 入库与开轮的可见性 | 收样的校验阶段不持锁、不改动目录，期间可正常开轮/取样；入库提交与开轮快照都走 SQLite 写事务串行化。每个轮次要么看到整批入库前的目录、要么看到整批入库后的目录，不可能看到半成品 |
| 旧轮次 / 升级 | 取图、批量取图、快照一律读该轮的 `round_samples` + `round_annotations`；入库后新增的样本对旧轮次返回 `404 sample_not_found`。旧版本数据库启动时自动迁移：给 `samples` 加 `source` 列，并为所有已存在轮次按升级时目录回填 `round_samples`，升级前开的轮次也只取当时已有样本 |
| 裁剪原点 | 只由 `sha256("plate-crop-v1:{seed}:{sample_no}")` 决定，与批次、顺序、线程、进程无关；不含任何可变 RNG 状态 |
| 取图 | 永远读该轮的冻结快照（样本范围 + 标注），绝不读实时目录。旧轮次首次取某个样本也照用开轮标注 |
| 框换算 | 先裁到图内，再减去裁剪原点；完全在图外的框丢弃并计入 `dropped_outside`；部分可见的框标 `clipped=true` 并附 `source_box` |
| 图像字节 | 渲染结果按 `(样图 sha256, 裁剪矩形)` 缓存到磁盘，先写临时文件再原子改名；同一请求并发时字节完全一致 |
| 更正 | `POST /corrections` 一次提交多张样本；**任一框越界/退化/标签为空则整批回滚**；`expected_rev` 做乐观锁；`correction_id` 幂等重放 |

已开轮次的快照**不会**被更正改动——这是有意的：同一轮训练期间数据必须稳定。
更正只影响实时目录和此后新开的轮次。需要一轮内用新标注，请开新轮。

### 轮次快照与更正的关系（实测）

```
POST /rounds {"name":"old", seed:42, crop:[320,240]}
GET  /rounds/old/samples/6        -> 快照 A
POST /corrections                 -> 目录改为标注 B，revision 0 -> 1
GET  /rounds/old/samples/6        -> 仍是快照 A（字节和框都不变）
POST /rounds {"name":"new", ...}  -> 快照 B
GET  /rounds/new/samples/6        -> 标注 B
```

## API 一览

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/health` | 健康检查（样图数、轮次数、收样批次数、当前标注修订号） |
| GET | `/revision` | 当前标注修订号，更正时作为 `expected_rev` |
| GET | `/samples` | 样图目录（含 sha256，内置 + 已入库） |
| GET | `/samples/{n}` | 单张样图 + **实时**标注 |
| GET | `/samples/{n}/image` | 原始 PNG（内置样图或批次入库图） |
| POST | `/batches` | **批量收样**（multipart：`batch_no` + `images[]` + `items` JSON）；成功返回各图样本号；同批号同内容重放 |
| GET | `/batches` / `/batches/{batch_no}` | 收样批号列表 / 单批明细与样本号映射 |
| POST | `/rounds` | 开轮，冻结当时的样本范围与整套标注 |
| GET | `/rounds` / `/rounds/{r}` | 轮次列表 / 详情（`sample_count` 即冻结范围大小） |
| GET | `/rounds/{r}/snapshot` | 该轮冻结的整套样本范围与标注（按样本分组，含无框样本） |
| GET | `/rounds/{r}/samples/{n}` | **确定性复取**：裁剪矩形、base64 可选、框、图像 sha256；样本号不在该轮冻结范围 → `404` |
| POST | `/rounds/{r}/batch` | 批量取图，`{"sample_nos":[5,2,2,9]}`；自动去重、按样本号排序；越出冻结范围 → `404` |
| GET | `/rounds/{r}/samples/{n}/image` | 裁剪图 PNG（哈希与 JSON 一致） |
| GET | `/rounds/{r}/samples/{n}/preview` | 带框预览 PNG，`/docs` 里可直接看 |
| POST | `/corrections` | 成批更正标注，失败整批退回 |

错误统一为 `{"code","message","details"}`，例如：
`round_not_found` / `sample_not_found` / `invalid_crop` / `round_exists` /
`revision_mismatch` / `invalid_annotation` / `correction_id_reused` /
`validation_error`；收样新增 `bad_image`（非 PNG/损坏/尺寸不符/超限）、
`invalid_intake`（items JSON 或数量不匹配等）、`batch_conflict`（同批号内容有变）、
`batch_not_found`。

## 在 /docs 里演示（入库前后开轮）

启动后打开 http://localhost:8000/docs ，按下面的顺序操作（也可以直接用 curl）。
内置目录是 12 张 960×640 样图，所以首批入库的样本号从 **13** 开始。

### 第 1 步：入库前开一轮 `before-intake`

`POST /rounds`（Swagger 里点 "Try it out"）：

```json
{"name": "before-intake", "seed": 20241203, "crop_width": 320, "crop_height": 240}
```

记下返回的 `sample_count: 12`。随后 `GET /rounds/before-intake/snapshot`
应看到恰好 12 个样本。

### 第 2 步：批量收样 `POST /batches`

在 `/docs` 的 **intake** 分组里展开 `POST /batches`，点 "Try it out"：

- `batch_no` 填 `LINE-A-20261203-01`
- `images` 选择 1..N 个 **960×640 PNG**（可直接用仓库 `samples/sample_0001.png`、
  `sample_0002.png`；也可以用 `python scripts/generate_samples.py` 重新生成）
- `items` 填与图片一一对应的 JSON 数组（无缺陷的图用空框）：

```json
[
  {"boxes": [{"label": "scratch", "x1": 30, "y1": 40, "x2": 300, "y2": 160}]},
  {"boxes": [{"label": "pit", "x1": 500, "y1": 400, "x2": 540, "y2": 440}]},
  {"boxes": []}
]
```

等价 curl（在仓库根目录执行）：

```bash
curl -s -X POST http://localhost:8000/batches \
  -F 'batch_no=LINE-A-20261203-01' \
  -F 'items=[{"boxes":[{"label":"scratch","x1":30,"y1":40,"x2":300,"y2":160}]},{"boxes":[]}]' \
  -F 'images=@samples/sample_0001.png;type=image/png' \
  -F 'images=@samples/sample_0002.png;type=image/png' | jq .
```

成功返回 `201`，`samples` 里是每张图的样本号（首批为 `13`、`14`）和 sha256。

演示退回：把任一框改成越界（如 `{"label":"pit","x1":900,"y1":600,"x2":961,"y2":640}`）
或上传一个非 PNG / 截断文件，接口返回 `422`，整批不入目录；
`GET /samples` 数量不变，`GET /batches/<批号>` 为 `404`，`data/ingested/` 无残留。

演示幂等/冲突：**原样**重放同一请求返回 `200 {"replayed": true, ...}` 且样本号仍是
`13,14`；改动任一框或换图字节后用同一批号提交，返回 `409 batch_conflict`。

### 第 3 步：入库后再开一轮 `after-intake`，对比旧轮

```json
{"name": "after-intake", "seed": 20241203, "crop_width": 320, "crop_height": 240}
```

- `GET /rounds/after-intake` → `sample_count` 变为 `14`（或 +N）；
  `GET /rounds/after-intake/samples/13` 能取到新图的裁剪与框，
  `/rounds/after-intake/samples/13/preview` 可在浏览器直接看带框预览。
- `GET /rounds/before-intake` → 仍是 `sample_count: 12`；
  `GET /rounds/before-intake/samples/13` 返回 `404 sample_not_found`——
  入库前开的轮次永远停在入库前的目录。
- 重启服务（`docker compose restart api` 或杀掉 uvicorn 再起）后：
  `GET /samples/13/image` 仍返回原 PNG；`before-intake` 仍只供 12 张，
  `after-intake` 仍按开轮范围供样。

确定性复取的老玩法依然成立：`GET /rounds/demo-01/samples/5` 记下来的
`crop.x/y`、`image_sha256`、框，重复请求或
`POST /rounds/demo-01/batch {"sample_nos":[5,1,5,9]}` 完全一致；
浏览器打开 `/rounds/demo-01/samples/5/preview` 看裁剪图和框。

一键活体脚本（自动完成退回、幂等、冲突、入库前后轮，以及用挂起的 multipart
上传制造“导入期间开轮”的真实交错）：

```bash
python scripts/selfcheck.py http://localhost:8000          # 原有确定性/更正/并发 17 项
python scripts/intake_check.py http://localhost:8000       # 批量收样 41 项
# 重启服务后再跑：
python scripts/intake_restart_check.py http://localhost:8000
```

更正示例（一次两张样本；最后一张的框故意越界会整批退回）：

```json
{
  "correction_id": "fix-20241203-a",
  "expected_rev": 0,
  "updates": [
    {"sample_no": 5, "boxes": [{"label": "scratch", "x1": 20, "y1": 30, "x2": 180, "y2": 90}]},
    {"sample_no": 6, "boxes": [{"label": "pit", "x1": 40, "y1": 40, "x2": 100, "y2": 100}]}
  ]
}
```

把任一 `x2` 改成 `961`（超过 960 宽）会返回 `422 invalid_annotation`，
两张样本都保持原样，`/revision` 也不变；已开轮次的快照同样不受影响。

## 自测

```bash
pip install -r requirements.txt pytest httpx
python -m pytest tests -q          # 36 项：原 21 项 + 批量收样/轮次冻结 15 项
python scripts/selfcheck.py http://localhost:8000          # 原确定性/更正/并发活体核对（17 项）
python scripts/intake_check.py http://localhost:8000        # 批量收样活体核对（41 项，含导入期间开轮）
python scripts/intake_restart_check.py http://localhost:8000  # 重启后批号取图与各轮范围核对
python scripts/generate_samples.py                         # 重新生成内置样图（可重复、字节一致）
```

`tests/test_intake.py` 用 TestClient + 临时数据目录覆盖：成功入库与编号续接、
无缺陷图、坏图（非 PNG/截断/尺寸不符）与越界框整批退回且目录无残留、
同批号重放/内容冲突、入库前后轮的范围冻结、**屏障式确定性的“校验期间开轮”**、
真实多线程交错、重启后编号取图与旧轮范围，以及从旧版 schema 自动迁移回填。

## 本次实测结果（批量收样轮次）

环境：本沙箱无 docker/docker compose 且无 root，无法实际执行
`docker compose up`；改用 `requirements.txt` 同一套 pinned 依赖
（fastapi 0.115.6 / Pillow 11.1.0 / pydantic 2.10.4 / python-multipart 0.0.20，
Python 3.11）在本机以 `uvicorn app.main:app --host 127.0.0.1 --port 8000`
启动，数据目录为默认 `data/`（SQLite + `data/ingested/` + 裁剪缓存），
完整跑通后再杀掉进程、用同一数据目录重启。

| 项目 | 结果 |
| --- | --- |
| 全量测试 `python -m pytest tests -q` | **36 passed**（原 21 项无回归 + 新增 15 项） |
| 原活体自检 `scripts/selfcheck.py`（全新库） | **17 项全 PASS**（确定性、32 并发、更正回滚、旧轮快照） |
| 收样活体 `scripts/intake_check.py`（真实 HTTP） | **41 项全 PASS** |
| 坏图退批（非 PNG 签名 / 截断 / 120×80 尺寸不符） | 均 `422 bad_image`；`/samples` 仍 12 张、`/batches/<号>` 404、`data/ingested/` 无文件 |
| 越界框退批（`x2=961>960`、退化、负坐标、空白标签） | `422 invalid_annotation`；批次与修订号不变；下一批仍从样本号 13 起编（未消耗编号） |
| 正常 3 图批次（含 1 张无框） | `201`，样本号 `[13,14,15]`，sha256 与上传字节一致，原图端点字节一致，文件落 `data/ingested/sample_000013..15.png` |
| 同批号原样重传 | `200 replayed=true`，编号仍 `[13,14,15]`，目录不增长 |
| 同批号改框 / 换图 | `409 batch_conflict`，原映射与目录不变 |
| 入库前开轮 `before-*` | `sample_count=12`，快照恰为 1..12，取 13 号 `404 sample_not_found`，批取 `[6,13]` 返回 404 且 details 点名 13；入库后签名不变 |
| 入库后开轮 `after-*` | `sample_count=15`，13 号新图裁剪/框正常，14 号无框且 `dropped_outside=0` |
| **导入期间开轮**（客户端用原始 socket 发送 multipart 到一半挂起，服务端仍在收 body） | 挂起期间开的 `during-*` 轮 `sample_count=15`（= 该大批入库前）、取 16 号 404、取 1 号 200；放行后 8 图大批 `201` 编号 `[16..23]`；`during-*` 提交后仍是 15 范围且 16 号 404；其后开的轮 `sample_count=23` |
| 并发开轮 vs 入库（16 轮 + 1 批，线程池） | 每个轮次 `sample_count` 只可能是 12 或 13，且详情计数 == 快照长度，无半成品视图 |
| 杀进程重启（同一 `data/`，含已入库 11 张、6 轮、2 批） | `scripts/intake_restart_check.py` 全 PASS：11 个批次样本按原编号取图且哈希/尺寸一致；6 个轮次的冻结范围、修订号、全范围批取全部一致；旧轮仍拒绝最新样本 23 |
| 旧版 schema 升级迁移（合成旧库 + 旧轮） | 启动自动加 `source` 列并回填 `round_samples`；旧轮 `sample_count=12`，其开轮时自定义框 `legacy-mark` 仍被投影复取；升级后入库 13 号对旧轮仍 404（pytest `test_pre_upgrade_round...`） |
| `/docs`、`/openapi.json` | `200`；schema 含 `POST /batches` 的 `multipart/form-data`（images 数组 + batch_no + items） |
| `docker-compose.yml` YAML 解析 | 合法（单服务 api、8000 端口、`plate-data:/app/data` 卷、healthcheck）；未实际 `docker compose up` |

### 上一轮基线（原有能力，仍全部通过）

| 项目 | 结果 |
| --- | --- |
| 单元/集成测试（pinned 依赖） | 当时 **21 passed**（本轮后为 36 passed） |
| 实时服务自检 `scripts/selfcheck.py` | 当时 **17 项全 PASS**（本轮重跑仍 17/17） |
| 32 个并发、各自乱序/重复的批量请求 vs 单张基线 | 全部逐字节 + 逐框一致 |
| 杀掉进程、清空渲染缓存、重启后复取 12 张 | 全部一致（缓存重新生成） |
| 越界框成批更正 / 过期 `expected_rev` / correction_id 重放 / 开轮后更正旧轮不变 | 均符合预期 |

## 已知余项 / 边界

- **未在本机执行 Docker Compose**：该沙箱内没有 `docker`/`docker compose` 可执行文件、
  没有 daemon socket，当前账户也无 root，因此 `docker compose up --build` 未实际跑过；
  Compose 文件与 Dockerfile 未改动结构（新模块 `app/intake.py` 会被 `COPY app ./app`
  自动打入，新增依赖 `python-multipart==0.0.20` 已写入 `requirements.txt`），
  功能用同一 pinned 依赖栈的 uvicorn 完整验证。需在有 Docker 的机器上执行
  `docker compose up --build -d` 后按上面的 `/docs` 流程再确认一次。
- **本地活体验证用的是默认 `data/` 目录**（非 Docker 具名卷）；Compose 中
  `plate-data` 挂载到 `/app/data`，SQLite、`ingested/` 新图与裁剪缓存都在该卷内，
  持久化路径与本地一致（`PLATE_DB_PATH=/app/data/plate.db` →
  `ingested` 目录为 `/app/data/ingested`）。
- **单 uvicorn 进程**：SQLite 已开 WAL + `BEGIN IMMEDIATE`，收样提交与开轮串行化；
  渲染缓存用原子改名，理论上多 worker 也安全，但默认只开 1 个进程，未做多 worker 压测。
- **收样校验在请求线程池内完成、图片字节暂存内存**：单图上限 24 MiB、每批上限 64 张；
  更大批量需要调常量或改成分片/对象存储。
- **批号内容指纹按上传字节 + 归一化框（含框顺序与标签）计算**：同一批号若客户端
  重新编码 PNG（像素相同但字节不同）或调整框顺序，会判定为内容冲突；这是“原样重传”
  语义的保守实现，符合“内容有变就报冲突”。
- **更正不回填旧轮、入库不扩展旧轮范围**：有意为之（训练期数据稳定）。需要新范围/新标注
  请显式开新轮。
- **坐标是半开区间像素框** `[x1,x2) × [y1,y2)`，`x2/y2` 为开区间上界；
  若对接要求包含式坐标，需要在客户端做 `+1` 转换。
- **样图是合成图**：`scripts/generate_samples.py` 生成，不是真实产线图；
  真实产线图只要是 960×640 PNG 即可直接走 `/batches`（尺寸以 `samples/manifest.json`
  的 `width/height` 为准，改 manifest 后收样校验基准随之改变）。
- 裁剪尺寸上限 4096、批取上限 256、单批更正 64 张、单批收样 64 张，都是保守常量，可按需调大。
