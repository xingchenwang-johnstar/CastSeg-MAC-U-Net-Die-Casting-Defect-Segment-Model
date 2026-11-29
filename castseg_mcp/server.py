# -*- coding: utf-8 -*-
"""CastSeg defect-detection MCP server.

Wraps the already deployed defect_api (FastAPI) as MCP tools so that
MCP-capable LLM clients (Claude Desktop / Cursor / VSCode Copilot / custom
agents) can call them directly.

Design principles
-----------------
1. This process performs **no inference**; it only translates protocol and
   reshapes results. It therefore needs neither torch nor a GPU and can run on
   any machine that can reach defect_api.
2. Tools return structured JSON plus an overlay image (MCP image content), so
   the model "sees" deterministic values computed by the service instead of
   guessing from the pixels itself.
3. Every number comes from the API response; this layer performs no derivation,
   which keeps all intermediate quantities traceable.

Usage
-----
    python server.py                 # stdio, launched by desktop clients
    python server.py --http          # streamable-http, for remote/container use
    python server.py --selftest      # only probe API connectivity, no MCP protocol

Environment variables
---------------------
    CASTSEG_BASE_URL        defect-detection service URL, default http://127.0.0.1:8000
    CASTSEG_TIMEOUT         per-request timeout in seconds, default 60
    CASTSEG_MAX_MB          local image size limit (MB), default 40
    CASTSEG_MCP_TRANSPORT   stdio / streamable-http, default stdio
    CASTSEG_MCP_HOST        HTTP mode bind address, default 127.0.0.1
    CASTSEG_MCP_PORT        HTTP mode port, default 9100
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import mimetypes
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from mcp.types import ImageContent, TextContent

# MCP Python SDK v1 exposes FastMCP, v2 renamed it to MCPServer with the same
# interface; support both here.
try:  # mcp < 2
    from mcp.server.fastmcp import FastMCP as _MCP
    _MCP_V2 = False
except ImportError:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _MCP
    _MCP_V2 = True

BASE_URL = os.environ.get("CASTSEG_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = float(os.environ.get("CASTSEG_TIMEOUT", "60"))
MAX_BYTES = int(os.environ.get("CASTSEG_MAX_MB", "40")) * 1024 * 1024

mcp = _MCP(
    "castseg",
    instructions=(
        "CastSeg internal defect detection for die-cast parts. Call inspect_defect "
        "with an X-ray image to obtain the whole-image defect ratio, detection boxes "
        "aggregated per connected defect region (including the defect ratio inside "
        "each box), and an overlay visualization. "
        "When answering users, every number must be quoted directly from the tool "
        "output and must not be estimated; for questions about defect causes or "
        "rejection criteria, ground the answer in retrieved knowledge-base content "
        "and cite the source."
    ),
)

_client: Optional[httpx.AsyncClient] = None


def client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(base_url=BASE_URL, timeout=TIMEOUT)
    return _client


# ------------------------------------------------------------- helper functions
def _fail(message: str, **extra: Any) -> List[TextContent]:
    payload = {"ok": False, "error": message}
    payload.update(extra)
    return [TextContent(type="text", text=json.dumps(payload, ensure_ascii=False, indent=2))]


def _load_image(path: str) -> bytes:
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"image not found: {p}")
    size = p.stat().st_size
    if size > MAX_BYTES:
        raise ValueError(
            f"image is {size / 1048576:.1f} MB, exceeding the {MAX_BYTES // 1048576} MB limit"
        )
    return p.read_bytes()


def _summarize(payload: Dict[str, Any], top_k: int = 5) -> Dict[str, Any]:
    """Shape the API response into a model-friendly summary (no value is altered)."""
    boxes = payload.get("boxes") or []
    ranked = sorted(boxes, key=lambda b: b.get("defect_pixels", 0), reverse=True)
    return {
        "ok": True,
        "filename": payload.get("filename"),
        "image_size": payload.get("image_size"),
        "overall_defect_ratio_percent": payload.get("image_defect_ratio"),
        "total_defect_pixels": payload.get("total_defect_pixels"),
        "component_count": payload.get("component_count"),
        "box_count": payload.get("box_count"),
        "threshold": payload.get("threshold"),
        "model_input_size": payload.get("model_input_size"),
        "device": payload.get("device"),
        "elapsed_seconds": payload.get("elapsed_seconds"),
        "max_box_defect_ratio_percent": max(
            [b.get("defect_ratio", 0.0) for b in boxes], default=0.0
        ),
        "top_boxes": [
            {
                "index": b.get("index"),
                "bbox_xywh": [b.get("x"), b.get("y"), b.get("w"), b.get("h")],
                "defect_pixels": b.get("defect_pixels"),
                "defect_ratio_percent": b.get("defect_ratio"),
                "component_count": b.get("component_count"),
            }
            for b in ranked[:top_k]
        ],
        "note": (
            "overall_defect_ratio_percent is the defect-pixel ratio over the whole image; "
            "max_box_defect_ratio_percent is the largest defect ratio among the detection "
            "boxes. Both are computed server-side with the same threshold and can be used "
            "directly for grading."
        ),
    }


async def _predict(
    filename: str, data: bytes, threshold: Optional[float], include_overlay: bool
) -> List[Any]:
    files = {"file": (filename, data, mimetypes.guess_type(filename)[0] or "image/png")}
    params: Dict[str, Any] = {"include_overlay": str(include_overlay).lower()}
    if threshold is not None:
        params["threshold"] = threshold
    try:
        resp = await client().post("/predict", params=params, files=files)
    except httpx.RequestError as error:
        return _fail(f"cannot reach detection service {BASE_URL}: {error}")

    if resp.status_code != 200:
        try:
            detail = resp.json().get("detail")
        except Exception:  # noqa: BLE001
            detail = resp.text[:400]
        return _fail(f"service returned HTTP {resp.status_code}: {detail}")

    payload = resp.json()
    overlay = payload.pop("overlay_png_base64", None)

    contents: List[Any] = [
        TextContent(
            type="text",
            text=json.dumps(_summarize(payload), ensure_ascii=False, indent=2),
        )
    ]
    if overlay:
        contents.append(ImageContent(type="image", data=overlay, mimeType="image/png"))
    return contents


# ------------------------------------------------------------------- MCP tools
@mcp.tool()
async def check_service() -> List[TextContent]:
    """Check whether the defect-detection service is online and the model loaded.

    Call this once before real inspection to avoid failures caused by a service
    that is not ready yet.

    Returns:
        JSON: status / api_version / model_loaded / model (device, input_size,
        default threshold).
    """
    try:
        resp = await client().get("/health")
    except httpx.RequestError as error:
        return _fail(f"cannot reach detection service {BASE_URL}: {error}")
    if resp.status_code != 200:
        return _fail(f"service returned HTTP {resp.status_code}: {resp.text[:300]}")
    return [TextContent(type="text", text=json.dumps(resp.json(), ensure_ascii=False, indent=2))]


@mcp.tool()
async def inspect_defect(
    image_path: str = "",
    image_base64: str = "",
    threshold: Optional[float] = None,
    include_overlay: bool = True,
) -> List[Any]:
    """Run defect detection on a single X-ray image, returning defect ratios,
    detection boxes and an overlay visualization.

    Provide one of the two inputs: image_path is a local path readable by the
    server; image_base64 is the base64 payload of the image (useful for
    cross-machine calls where client and server differ). When both are given,
    image_path takes precedence.

    Args:
        image_path: Image path, supports png/jpg/bmp/tif.
        image_base64: Base64 of the image bytes (a data:image/png;base64, prefix
            is accepted).
        threshold: Segmentation threshold in (0.01, 0.99); leave empty to use the
            server default (usually 0.5). A higher threshold means stricter
            criteria and fewer boxes; a lower one is more sensitive but may
            increase false positives.
        include_overlay: Whether to return the overlay visualization (MCP image
            content). Disable to speed up the response.

    Returns:
        The text part is a JSON summary: whole-image defect ratio, box count,
        maximum in-box defect ratio and the top boxes; the image part is the
        overlay result (defect mask in red, detection boxes in green).
    """
    if threshold is not None and not (0.01 <= threshold <= 0.99):
        return _fail("threshold must be within [0.01, 0.99]")

    filename = "image.png"
    if image_path:
        try:
            data = _load_image(image_path)
        except (FileNotFoundError, ValueError) as error:
            return _fail(str(error))
        filename = Path(image_path).name
    elif image_base64:
        raw = image_base64.split(",", 1)[-1] if image_base64.startswith("data:") else image_base64
        try:
            data = base64.b64decode(raw, validate=True)
        except Exception as error:  # noqa: BLE001
            return _fail(f"failed to decode image_base64: {error}")
    else:
        return _fail("either image_path or image_base64 is required")

    return await _predict(filename, data, threshold, include_overlay)


@mcp.tool()
async def inspect_batch(
    image_paths: List[str],
    threshold: Optional[float] = None,
) -> List[TextContent]:
    """Inspect several images at once and return per-image defect ratios and box
    counts, which makes batch statistics straightforward.

    Args:
        image_paths: List of image paths readable by the server.
        threshold: A single segmentation threshold for all images; leave empty to
            use the server default.

    Returns:
        JSON: per-image summaries plus batch aggregates (mean defect ratio, max
        defect ratio, number of defective images). Batch mode omits overlay
        images to keep responses small.
    """
    if not image_paths:
        return _fail("image_paths is empty")
    if len(image_paths) > 50:
        return _fail("at most 50 images per batch call")

    rows: List[Dict[str, Any]] = []
    for path in image_paths:
        try:
            data = _load_image(path)
        except (FileNotFoundError, ValueError) as error:
            rows.append({"path": path, "ok": False, "error": str(error)})
            continue
        contents = await _predict(Path(path).name, data, threshold, include_overlay=False)
        first = contents[0]
        info = json.loads(first.text)
        if info.get("ok"):
            rows.append(
                {
                    "path": path,
                    "ok": True,
                    "overall_defect_ratio_percent": info["overall_defect_ratio_percent"],
                    "box_count": info["box_count"],
                    "max_box_defect_ratio_percent": info["max_box_defect_ratio_percent"],
                    "elapsed_seconds": info["elapsed_seconds"],
                }
            )
        else:
            rows.append({"path": path, "ok": False, "error": info.get("error")})

    valid = [r for r in rows if r.get("ok")]
    summary = {
        "ok": True,
        "count": len(rows),
        "succeeded": len(valid),
        "failed": len(rows) - len(valid),
        "mean_defect_ratio_percent": round(
            sum(r["overall_defect_ratio_percent"] for r in valid) / len(valid), 4
        ) if valid else None,
        "max_defect_ratio_percent": max(
            [r["overall_defect_ratio_percent"] for r in valid], default=None
        ),
        "items": rows,
    }
    return [TextContent(type="text", text=json.dumps(summary, ensure_ascii=False, indent=2))]


@mcp.tool()
async def get_boxes(
    image_path: str = "",
    image_base64: str = "",
    threshold: Optional[float] = None,
) -> List[TextContent]:
    """Return detection-box details only (no overlay), suited to per-box
    localization analysis.

    Args:
        image_path: Image path.
        image_base64: Base64 of the image (alternative to image_path).
        threshold: Segmentation threshold.

    Returns:
        JSON: all detection boxes [{index, x, y, w, h, box_area, defect_pixels,
        defect_ratio(%), component_count, component_ids}], sorted by in-box
        defect pixels in descending order.
    """
    contents = await inspect_defect(
        image_path=image_path,
        image_base64=image_base64,
        threshold=threshold,
        include_overlay=False,
    )
    head = contents[0]
    info = json.loads(head.text)
    if not info.get("ok"):
        return [head]
    return [
        TextContent(
            type="text",
            text=json.dumps(
                {
                    "ok": True,
                    "box_count": info["box_count"],
                    "boxes": info["top_boxes"],
                    "hint": (
                        "Only the top 5 boxes by defect pixels are returned; use the raw "
                        "inspect_defect response for the complete list."
                    ),
                },
                ensure_ascii=False,
                indent=2,
            ),
        )
    ]


# --------------------------------------------------------- resources and prompts
@mcp.resource("castseg://health")
async def health_resource() -> str:
    """Health status of the detection service (as a resource, easy for clients
    to read at any time)."""
    contents = await check_service()
    return contents[0].text


@mcp.resource("castseg://api/info")
async def api_info_resource() -> str:
    """Service metadata and server-side default parameters."""
    try:
        resp = await client().get("/")
    except httpx.RequestError as error:
        return json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False)
    return json.dumps(resp.json(), ensure_ascii=False, indent=2)


@mcp.prompt()
def defect_report(
    filename: str = "inspected part", standard: str = "company technical specification"
) -> str:
    """Prompt template that produces a defect inspection report."""
    return (
        f"Based on the output of inspect_defect, write an internal defect analysis "
        f"report for \"{filename}\" covering:\n"
        "1) Overview: image size, segmentation threshold, whole-image defect ratio, "
        "number of detection boxes;\n"
        "2) Main defect regions: list the top 3 regions by in-box defect ratio in "
        "descending order, with coordinates, size and ratio;\n"
        "3) Grading: give a preliminary pass / attention / reject verdict based on "
        "the whole-image defect ratio and the maximum in-box defect ratio;\n"
        "4) Causes and recommendations: explain plausible causes (filling, venting, "
        "die temperature, shot profile, etc.) using the retrieved knowledge-base "
        f"content, and give process recommendations against \"{standard}\".\n"
        "Constraints: every number must be quoted directly from the tool output and "
        "must not be estimated; cite the source whenever knowledge-base content is "
        "used; if the output is insufficient for a verdict, state explicitly what is "
        "missing and request a retake or manual re-inspection."
    )


# --------------------------------------------------------------------- entrypoint
async def _selftest() -> int:
    print(f"[selftest] base_url = {BASE_URL}")
    try:
        health = await client().get("/health")
        print("[selftest] /health ->", health.status_code, health.text[:200])
    except httpx.RequestError as error:
        print("[selftest] connection failed:", error)
        return 1

    root = Path(__file__).resolve().parent
    sample = os.environ.get("CASTSEG_SELFTEST_IMAGE")
    if not sample:
        for cand in root.parent.glob("xidata/val/images/*.png"):
            sample = str(cand)
            break
    if not sample or not Path(sample).is_file():
        print(
            "[selftest] no test image found, skipping /predict "
            "(set CASTSEG_SELFTEST_IMAGE to specify one)"
        )
        return 0

    contents = await inspect_defect(image_path=sample, include_overlay=True)
    print("[selftest] /predict text:", contents[0].text[:400])
    print("[selftest] image content blocks:", len(contents) - 1)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="CastSeg MCP server")
    parser.add_argument("--http", action="store_true", help="run over streamable-http")
    parser.add_argument(
        "--selftest", action="store_true", help="only verify connectivity to the detection service"
    )
    args = parser.parse_args()

    if args.selftest:
        sys.exit(asyncio.run(_selftest()))

    transport = "streamable-http" if args.http else os.environ.get(
        "CASTSEG_MCP_TRANSPORT", "stdio"
    )
    host = os.environ.get("CASTSEG_MCP_HOST", "127.0.0.1")
    port = int(os.environ.get("CASTSEG_MCP_PORT", "9100"))

    if transport in ("http", "streamable-http"):
        try:
            mcp.run(transport="streamable-http", host=host, port=port)  # mcp >= 2
        except TypeError:
            mcp.settings.host = host  # mcp < 2
            mcp.settings.port = port
            mcp.run(transport="streamable-http")
    else:
        mcp.run()


if __name__ == "__main__":
    main()
