# CastSeg — X-Ray Internal Defect Detection for Die-Cast Parts

Two cooperating components that turn a defect-segmentation model into something a
large language model can actually use:

- **`castseg_api/`** — FastAPI + PyTorch inference service (needs a GPU).
- **`castseg_mcp/`** — MCP server that exposes the service as tools (needs no GPU).

---

## 1. Background: the problem this targets

Die-cast parts (aluminium, zinc, magnesium) fail from *internal* defects that are
invisible from the outside: gas porosity, shrinkage porosity, oxide films and
inclusions, cold shuts. The standard non-destructive way to find them is X-ray
(radiographic) inspection — the part is penetrated by X-rays and the resulting
greyscale image shows density variations, where pores appear as dark or bright
spots depending on the setup.

Reading those images is the bottleneck:

- it is slow and operator-dependent,
- small scattered porosity is easy to miss,
- two inspectors rarely agree on a severity number,
- the output is an image, not data that a downstream system can consume.

This project addresses exactly that step. A U-Net segmentation network
(VGG encoder + micro-ASPP + CBAM attention) predicts a pixel-level defect mask;
connected-component post-processing turns the mask into detection boxes with
quantified defect ratios. The result is a small JSON payload plus an overlay
image — and because that payload is deterministic, it can be handed to an LLM
through MCP and quoted verbatim instead of being guessed at.

**Scope note:** this is a screening and documentation aid. It is not a certified
NDT system, and it does not replace a qualified inspector or an acceptance
standard agreed with your customer.

---

## 2. What the model produces

![Input, mask and overlay](docs/images/figure_pipeline.png)

*Real output of the bundled model: the X-ray image, the binary defect mask, and the
final overlay (mask in red, detection boxes in green, each box labelled with its
in-box defect ratio). The whole-image defect ratio, box count and largest in-box
ratio are reported alongside.*

The same model on parts with different severity levels:

![Three severity cases](docs/images/figure_cases.png)

*Top row: input. Bottom row: model overlay. Case A is an almost clean part
(0.05 % of the image flagged), Case B shows scattered porosity, Case C has a
concentrated defect where a single box reaches 49.17 % in-box defect ratio.*

Because the ratio is measured, not eyeballed, the numbers can be compared across
parts, batches and shifts — and they can be thresholded into a grading rule.

---

## 3. Repository layout

```
castseg_api/                  inference service — GPU, torch
├── defect_api.py             FastAPI app: GET /, GET /health, POST /predict
├── defect_pipeline.py        DefectPipeline: preprocess → infer → post-process
├── defect_postprocess.py     connected components, small-box merge, overlap removal
├── torch_unet_vgg_microaspp_cbam.py
│                             PyTorch rebuild of the Keras model architecture
├── torch_teacher_unet.pth    model weights (~95 MB)
└── requirements.txt          fastapi, uvicorn, python-multipart, numpy, pillow, torch

castseg_mcp/                  MCP server — protocol only, no torch
├── server.py                 MCP tools / resources / prompt
├── requirements.txt          mcp, httpx
├── docs/images/              figures used by this README
└── README.md                 this file
```

### What lives where

| Path | Responsibility | Depends on |
| --- | --- | --- |
| `defect_api.py` | HTTP surface, request validation, upload limits, model lifecycle | `defect_pipeline.py` |
| `defect_pipeline.py` | preprocessing, device selection, inference, overlay rendering, JSON assembly | torch, pillow, numpy |
| `defect_postprocess.py` | mask → connected components → boxes → small-box merge → overlap removal | numpy, pillow |
| `torch_unet_vgg_microaspp_cbam.py` | rebuilds the Keras graph in PyTorch and loads the checkpoint | torch |
| `server.py` | MCP tools, error shaping, image content blocks | mcp, httpx (no torch) |

---

## 4. Architecture

```
LLM client (Claude Desktop / Cursor / agent)
        │  MCP over stdio or streamable-http
        ▼
castseg_mcp/server.py ──── HTTP ────▶ castseg_api/defect_api.py ──▶ torch + CUDA
   protocol translation                model load, inference,
   result shaping, image blocks        post-processing, overlay PNG
```

The split is deliberate:

- The **API** is the only component that needs torch, CUDA and the 95 MB checkpoint.
  It can sit on the GPU box.
- The **MCP server** only translates protocol and shapes results. It runs anywhere
  that can reach the API — a laptop, a container, the same machine.
- Every number returned through MCP comes from the API response. The MCP layer
  performs no arithmetic of its own, so nothing in the chain is unaccounted for.

---

## 5. Requirements

| Item | Notes |
| --- | --- |
| Python | 3.10 or newer (tested with a conda env on Windows) |
| GPU | NVIDIA GPU with a working CUDA build of torch. CPU works (`DEFECT_DEVICE=cpu`) but is much slower |
| RAM | 4 GB+ free for the service process |
| Disk | ~95 MB for the checkpoint, plus a torch install |
| Network | MCP side must reach the API side over HTTP |

Measured on the development machine (CUDA, 512–1024 px inputs): **0.1–0.4 s per
image**, model load plus warmup **4–6 s**.

---

## 6. Installation

```powershell
# 1. inference side
cd castseg_api
pip install -r requirements.txt

# 2. MCP side (same env is fine, or a lighter one)
cd ..\castseg_mcp
pip install -r requirements.txt
```

If you already have a torch environment with CUDA, reuse it for the API side —
only `fastapi`, `uvicorn`, `python-multipart`, `numpy`, `pillow` are usually
missing.

---

## 7. Run it

### 7.1 Start the API

```powershell
cd castseg_api
$env:DEFECT_API_PORT = "8000"     # pick another port if 8000 is taken
python defect_api.py
```

Verify:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
# {"status":"ok","api_version":"2.0.0","model_loaded":true,
#  "model":{"model_path":"...torch_teacher_unet.pth","device":"cuda",
#           "input_size":256,"default_threshold":0.5},"error":null}
```

`model_loaded: false` means the checkpoint or CUDA could not be loaded; the
`error` field carries the reason.

### 7.2 Start the MCP server

The MCP server must know where the API is:

```powershell
cd castseg_mcp
$env:CASTSEG_BASE_URL = "http://127.0.0.1:8000"

python server.py --selftest     # one-shot connectivity + inference check
python server.py                # stdio mode, for desktop clients
python server.py --http         # streamable-http on 127.0.0.1:9100
```

`--selftest` prints the `/health` response, runs one inference on a sample image
and reports how many image content blocks came back. If that works, the chain is
complete; nothing else needs to be verified before wiring up a client.

---

## 8. API reference

### `POST /predict`

| Parameter | In | Description |
| --- | --- | --- |
| `file` | multipart form | image to inspect (png / jpg / bmp / tif), ≤ 40 MB by default |
| `threshold` | query, optional | segmentation threshold in `[0.01, 0.99]`, defaults to the service setting (0.5) |
| `include_overlay` | query, optional | `true` to also return the overlay PNG as base64 (default `false`) |

Response (trimmed to two boxes):

```json
{
  "filename": "187_5.png",
  "image_size": {"width": 1024, "height": 1024},
  "image_pixels": 1048576,
  "total_defect_pixels": 15672,
  "image_defect_ratio": 1.494598,
  "component_count": 14,
  "box_count": 5,
  "min_box_side": 103,
  "threshold": 0.5,
  "model_input_size": 256,
  "device": "cuda",
  "probability_max": 1.0,
  "elapsed_seconds": 0.3284,
  "boxes": [
    {"index": 1, "x": 420, "y": 40, "w": 120, "h": 116, "box_area": 13920,
     "defect_pixels": 6845, "defect_ratio": 49.173851,
     "component_count": 2, "component_ids": [1, 2]}
  ],
  "overlay_png_base64": "iVBORw0KGgo..."
}
```

Field meanings:

| Field | Meaning |
| --- | --- |
| `image_defect_ratio` | percentage of the whole image classified as defect |
| `total_defect_pixels` / `component_count` | raw mask area and number of connected defect regions |
| `boxes[].defect_ratio` | percentage of defect pixels **inside that box** — this is the local severity |
| `boxes[].box_area`, `defect_pixels` | supporting numbers, useful for auditing |
| `min_box_side` | minimum allowed box side (10 % of the image short side) |
| `elapsed_seconds` | inference + post-processing time, excluding upload |

### `GET /health`, `GET /`

`/health` reports readiness and the loaded model configuration; `/` lists the
service name, version, endpoints and whether the model is loaded.

---

## 9. MCP surface

### Tools

| Tool | Arguments | Returns |
| --- | --- | --- |
| `check_service` | — | `/health` payload: status, api_version, model_loaded, model config |
| `inspect_defect` | `image_path` or `image_base64`, `threshold?`, `include_overlay=true` | JSON summary **plus** the overlay as an MCP image content block |
| `inspect_batch` | `image_paths` (≤ 50), `threshold?` | per-image ratios plus batch mean/max defect ratio, no images |
| `get_boxes` | `image_path` or `image_base64`, `threshold?` | top 5 boxes by defect pixels, no image |

### Resources and prompt

| Kind | Name | Purpose |
| --- | --- | --- |
| resource | `castseg://health` | health status as readable text |
| resource | `castseg://api/info` | service metadata and default parameters |
| prompt | `defect_report` | report template: overview → top regions → grading → causes and recommendations |

### Example tool result

The text block is the summary an LLM should quote from:

```json
{
  "ok": true,
  "filename": "187_5.png",
  "image_size": {"width": 1024, "height": 1024},
  "overall_defect_ratio_percent": 1.494598,
  "total_defect_pixels": 15672,
  "component_count": 14,
  "box_count": 5,
  "threshold": 0.5,
  "model_input_size": 256,
  "device": "cuda",
  "elapsed_seconds": 0.3284,
  "max_box_defect_ratio_percent": 49.173851,
  "top_boxes": [
    {"index": 1, "bbox_xywh": [420, 40, 120, 116],
     "defect_pixels": 6845, "defect_ratio_percent": 49.173851, "component_count": 2}
  ],
  "note": "overall_defect_ratio_percent is the defect-pixel ratio over the whole image; ..."
}
```

…followed by an `image/png` content block holding the overlay.

Two aggregates are provided on purpose:

- `overall_defect_ratio_percent` — how much of the part is defective;
- `max_box_defect_ratio_percent` — how bad the worst single region is.

A part can be fine overall yet contain one severe local defect, so grading rules
usually need both.

---

## 10. Connect an LLM client

The MCP server speaks stdio, so any client that can spawn a process can use it.
Register it like this (absolute paths, Windows separators escaped):

```json
{
  "mcpServers": {
    "castseg": {
      "command": "D:\\path\\to\\python.exe",
      "args": ["D:\\path\\to\\castseg_mcp\\server.py"],
      "env": { "CASTSEG_BASE_URL": "http://127.0.0.1:8000" }
    }
  }
}
```

Where that file lives:

| Client | Location |
| --- | --- |
| Claude Desktop (Windows) | `%APPDATA%\Claude\claude_desktop_config.json` |
| Cursor | `%USERPROFILE%\.cursor\mcp.json`, or `.cursor/mcp.json` per project |
| VS Code (Copilot) | `.vscode/mcp.json`, under a `servers` key |

Restart the client after editing the file. Then ask it something like
*"run check_service, then inspect D:\parts\sample.png and tell me the defect ratio"* —
the model should call `check_service` and `inspect_defect` and quote the returned
numbers instead of inventing them.

---

## 11. Deployment options

### 11.1 Everything on one machine (simplest)

Start `defect_api.py`, keep `CASTSEG_BASE_URL` at `http://127.0.0.1:8000`, let the
client launch `server.py`. Nothing is exposed to the network.

### 11.2 GPU box + MCP elsewhere

```powershell
# on the GPU machine
cd castseg_api
$env:DEFECT_API_HOST = "0.0.0.0"
$env:DEFECT_API_PORT = "8000"
python defect_api.py
```

```powershell
# anywhere that can reach it
$env:CASTSEG_BASE_URL = "http://gpu-host:8000"
cd castseg_mcp
python server.py
```

Open only the API port, and prefer a VPN or an internal network: the API has no
authentication.

### 11.3 MCP over HTTP instead of stdio

Useful when the client cannot spawn processes (web clients, containers):

```powershell
$env:CASTSEG_MCP_TRANSPORT = "streamable-http"
$env:CASTSEG_MCP_HOST = "0.0.0.0"
$env:CASTSEG_MCP_PORT = "9100"
python server.py --http
```

The client then connects to `http://<host>:9100` instead of spawning a command.
Again: no built-in auth, put it behind a reverse proxy or VPN if it is reachable
from outside.

### 11.4 Run as a background service

Windows, via NSSM:

```powershell
nssm install CastSegApi "D:\path\to\python.exe" "defect_api.py"
nssm set CastSegApi AppDirectory "D:\path\to\castseg_api"
nssm set CastSegApi AppEnvironmentExtra DEFECT_API_PORT=8000
nssm start CastSegApi
```

Linux, via systemd:

```ini
[Unit]
Description=CastSeg defect API
After=network.target

[Service]
WorkingDirectory=/opt/castseg/castseg_api
Environment=DEFECT_API_PORT=8000
ExecStart=/opt/conda/envs/castseg/bin/python defect_api.py
Restart=always

[Install]
WantedBy=multi-user.target
```

### 11.5 Containers

Nothing here is container-specific, but note two constraints: the image needs a
CUDA-capable torch build plus `nvidia-container-toolkit` on the host, and the
95 MB checkpoint should be mounted or baked in rather than downloaded at
startup — the service loads it during lifespan startup and reports
`model_loaded: false` if it is missing.

---

## 12. Tuning and grading

The only runtime knob that changes results is the segmentation threshold.

![Threshold sensitivity](docs/images/figure_threshold.png)

*Same image at 0.30 / 0.50 / 0.70. A lower threshold is more sensitive (more
pixels flagged, ratios go up), a higher threshold is stricter. Box count stayed
at 3 here, but the ratios moved from 1.98 % to 1.62 % overall.*

Practical rules:

- **Keep one threshold per product family.** Mixing thresholds across a batch
  makes ratios incomparable.
- **Tune on labelled data**, not on single images: sweep 0.3–0.7, look at missed
  defects versus false positives, and pick the point that matches your acceptance
  criterion.
- **Use both aggregates.** `overall_defect_ratio_percent` catches diffuse
  porosity; `max_box_defect_ratio_percent` catches a single severe region.
- Post-processing constants live in `castseg_api/defect_postprocess.py`:
  `MIN_BOX_SIDE_RATIO = 0.1` (minimum box side as a fraction of the image short
  side) and `MAX_MERGE_DISTANCE_RATIO = 0.25` (nearest-neighbour merge distance).
  Raise the first one for coarser boxes, lower it to keep small defects separate.

Example grading table — **illustrative only**, replace it with your own standard:

| Overall ratio | Max in-box ratio | Suggested action |
| --- | --- | --- |
| < 0.5 % | < 10 % | accept |
| 0.5–2 % | 10–30 % | review, log for trend analysis |
| > 2 % | > 30 % | reject or re-inspect, confirm manually |

---

## 13. Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `check_service` returns 404 or unexpected fields | `CASTSEG_BASE_URL` points at another service. Check the port owner: `Get-NetTCPConnection -LocalPort 8000 -State Listen` |
| API exits with `address already in use` | port taken; set `DEFECT_API_PORT=8001` (and update `CASTSEG_BASE_URL`) |
| `cannot reach detection service` | API not started, or host/port wrong; confirm with `/health` first |
| `/health` shows `model_loaded: false` | checkpoint missing at `castseg_api/torch_teacher_unet.pth`, or set `DEFECT_MODEL_PATH`; the `error` field names the cause |
| `device` reports `cpu` | no CUDA build of torch, or `DEFECT_DEVICE=cpu`; expect several times slower inference |
| First call takes seconds | model load and warmup; later images are ~0.1–0.4 s |
| Tool call returns a huge response | disable the overlay (`include_overlay=false`) or use `get_boxes` |
| Mojibake in a Windows console | console code page is GBK while payloads are UTF-8; harmless, correct in clients |
| Client cannot start the server | use the absolute path to `python.exe`; a store-installed python or a venv not on `PATH` both fail silently |

---

## 14. Limitations

- Trained on one X-ray dataset; a different machine, voltage, detector or
  material will shift the intensity distribution and can degrade accuracy.
  Re-validate before trusting it elsewhere.
- Binarised pixel ratios are not a substitute for porosity grade assessment
  (e.g. ASTM E505 style reference images) — map the ratios to your own standard.
- Sparse, film-like artefacts (scratches, part edges) can be flagged; keep the
  threshold conservative and review borderline parts.
- The API is unauthenticated by design; deploy it on a trusted network.

---

## 15. Dataset

The `xidata/` sample set used for the figures is not part of the two component
folders. Point the tools at your own images; `--selftest` falls back to the first
`xidata/val/images/*.png` if present, or use `CASTSEG_SELFTEST_IMAGE`.
