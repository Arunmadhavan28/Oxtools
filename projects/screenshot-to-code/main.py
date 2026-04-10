"""
main.py  —  Screenshot to Code API  (v4)

Pipeline
--------
1. Validate the caller's IP against the in-memory rate limit store.
   Raise HTTP 429 if the session quota (RATE_LIMIT_MAX_REQUESTS) is exceeded.
2. Compress the uploaded image with Pillow (max 1024 px, RGB JPEG).
3. Send the compressed image to the caller-selected vision model via the
   Oxlo API to generate a complete HTML + Tailwind document.
4. Render that HTML in a headless Chromium browser (Playwright) inside a
   temporary file, and capture a viewport screenshot.
5. Pixel-diff the original image (resized to viewport dimensions) against
   the Playwright screenshot using PIL.ImageChops.  Calculate an exact
   accuracy percentage from the ratio of identical pixels to total pixels.
6. Return { code, accuracy_score } to the caller.  If Playwright is
   unavailable or fails, accuracy_score is returned as null.

API surface
-----------
GET  /api/oxtools  →  tool manifest (list-wrapped for the Oxlo registry)
POST /api/generate →  multipart form upload (file + model_id); JSON response
GET  /             →  static/index.html
"""

from __future__ import annotations

import os
import json
import time
import asyncio
import base64
import tempfile
import threading
from io import BytesIO
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Form, Request, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from openai import OpenAI
from PIL import Image, ImageChops

# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

app = FastAPI(title="Screenshot to Code", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MANIFEST_PATH: Path = Path(__file__).parent / "oxlo-manifest.json"

# Viewport used for both Playwright rendering and image resizing.
# 1280 × 800 is a common baseline for UI diffing.
VIEWPORT_WIDTH: int = 1280
VIEWPORT_HEIGHT: int = 800

# Maximum longest-side dimension when compressing the uploaded image before
# sending it to the vision model.
COMPRESS_MAX_PX: int = 1024
COMPRESS_JPEG_QUALITY: int = 85

# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------
RATE_LIMIT_MAX_REQUESTS: int = 5
_rate_limit_store: dict[str, int] = {}
_rate_limit_lock: threading.Lock = threading.Lock()# ---------------------------------------------------------------------------
# Manifest endpoint
# ---------------------------------------------------------------------------


@app.get("/api/oxtools")
async def serve_tool_manifest() -> JSONResponse:
    """
    Return the contents of oxlo-manifest.json.

    The Oxlo registry client expects a JSON array; the manifest dict is
    therefore wrapped in a single-element list.

    Raises:
        HTTPException 404 if the manifest file does not exist on disk.
    """
    if not MANIFEST_PATH.exists():
        raise HTTPException(status_code=404, detail="oxlo-manifest.json not found.")
    with open(MANIFEST_PATH, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return JSONResponse(content=[data])


# ---------------------------------------------------------------------------
# Image compression
# ---------------------------------------------------------------------------


def compress_uploaded_image(raw_bytes: bytes) -> tuple[str, str, Image.Image]:
    """
    Decode, resize, and re-encode an uploaded image for vision-model delivery.

    Steps:
      - Open the raw bytes with Pillow.
      - Convert to RGB (removes alpha channel from PNGs and paletted images).
      - Constrain the longest side to COMPRESS_MAX_PX using thumbnail(), which
        preserves the aspect ratio.
      - Encode the result as a JPEG at COMPRESS_JPEG_QUALITY.

    Returns:
        Tuple of (base64_string, mime_type, pillow_image_object).
        The Pillow image object is returned so the caller can reuse it for
        the pixel-diff step without decoding a second time.

    Raises:
        HTTPException 422 if the bytes cannot be decoded as an image.
    """
    try:
        img: Image.Image = Image.open(BytesIO(raw_bytes))
        if img.mode != "RGB":
            img = img.convert("RGB")
        img.thumbnail((COMPRESS_MAX_PX, COMPRESS_MAX_PX))
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=COMPRESS_JPEG_QUALITY)
        encoded = base64.standard_b64encode(buf.getvalue()).decode("utf-8")
        return encoded, "image/jpeg", img
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Image pre-processing failed: {exc}",
        ) from exc


# ---------------------------------------------------------------------------
# Code generation
# ---------------------------------------------------------------------------

_GENERATION_SYSTEM_PROMPT = """
You are an expert frontend developer and UI architect. Recreate the provided UI screenshot identically using HTML and Tailwind CSS.
CRITICAL INSTRUCTIONS:
1. Structure First: Analyze the layout. Rigorously use Flexbox (`flex`, `items-center`, `justify-between`) and CSS Grid to align elements perfectly. 
2. Pixel Perfection: Use exact Tailwind arbitrary values for spacing, sizing, and colors (e.g., `w-[15px]`, `bg-[#ff6600]`, `p-[12px]`). Do not guess with standard Tailwind classes.
3. Typography: Replicate font sizes, weights, and alignments exactly. 
4. Images & Icons: Generate accurate inline SVG code for icons. Use `https://placehold.co/WIDTHxHEIGHT/EFEFEF/CCCCCC` for complex images.
5. Zero Interactivity: NO `<script>` tags, custom Javascript, or onclick handlers. 
OUTPUT FORMAT: Return ONLY raw HTML starting with `<!DOCTYPE html>`. Include the Tailwind CDN in the `<head>`.
""".strip()


def build_image_url_part(b64: str, mime: str) -> dict:
    """Return a vision message part containing an inline base64 image."""
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime};base64,{b64}"},
    }


def call_vision_model(
    client: OpenAI,
    image_b64: str,
    mime_type: str,
    previous_code: Optional[str] = None,
    update_prompt: Optional[str] = None,
) -> str:
    """
    Send the screenshot to the vision model and return the generated HTML.

    Args:
        client:     Initialised OpenAI client pointed at api.oxlo.ai/v1.
        image_b64:  Base64-encoded JPEG of the compressed screenshot.
        mime_type:  MIME type string for the image data URI.

    Returns:
        Raw HTML string as returned by the model.

    Raises:
        HTTPException 502 on any API-level error.
    """
    _MAX_ATTEMPTS = 2  # Initial attempt + one concurrency retry.

    for attempt in range(_MAX_ATTEMPTS):
        try:
            if previous_code and update_prompt:
                text_instruction = f"You previously generated HTML for this UI. CURRENT HTML:\n```html\n{previous_code}\n```\nUSER UPDATE REQUEST: {update_prompt}\nApply the user's update. Return ONLY the raw updated HTML document. Maintain previous structural fidelity."
            else:
                text_instruction = "Convert this UI screenshot into a complete, self-contained HTML document using Tailwind CSS. Return ONLY the raw HTML."

            response = client.chat.completions.create(
                model="kimi-k2.5",
                messages=[
                    {"role": "system", "content": _GENERATION_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            build_image_url_part(image_b64, mime_type),
                            {
                                "type": "text",
                                "text": text_instruction,
                            },
                        ],
                    },
                ],
                max_tokens=2048,
            )
            return response.choices[0].message.content or ""

        except Exception as exc:
            # Detect upstream concurrency throttle and retry once.
            exc_str = str(exc)
            is_concurrency_429 = (
                "429" in exc_str and "Concurrency limit exceeded" in exc_str
            )
            if is_concurrency_429 and attempt == 0:
                # Try to extract retry_after from the exception body.
                retry_after: int = 5  # safe default
                try:
                    # openai-python wraps the JSON body in exc.body or exc.response.
                    body: dict = {}
                    if hasattr(exc, "body") and isinstance(exc.body, dict):
                        body = exc.body
                    elif hasattr(exc, "response"):
                        body = exc.response.json()
                    retry_after = int(body.get("retry_after", retry_after))
                except Exception:
                    pass
                time.sleep(retry_after)
                continue  # proceed to attempt 1

            raise HTTPException(
                status_code=502,
                detail=f"Oxlo API request failed: {exc}",
            ) from exc

    # Should be unreachable, but satisfies type checkers.
    raise HTTPException(status_code=502, detail="Oxlo API request failed after retry.")


# ---------------------------------------------------------------------------
# Headless render + pixel diff
# ---------------------------------------------------------------------------


async def render_html_and_diff(
    html_source: str,
    reference_image: Image.Image,
) -> Optional[str]:
    """
    Render the generated HTML in a headless Chromium browser and compute a
    pixel-accurate similarity score against the original screenshot.

    Algorithm:
      1. Write html_source to a temporary file.
      2. Launch Playwright Chromium with a fixed viewport (VIEWPORT_WIDTH ×
         VIEWPORT_HEIGHT).
      3. Navigate to the file URI and take a full-page screenshot as PNG bytes.
      4. Open the screenshot with Pillow.
      5. Resize the reference image to match the Playwright screenshot
         dimensions exactly (LANCZOS resampling for quality).
      6. Compute the per-channel absolute difference via PIL.ImageChops.difference.
      7. Convert the difference image to greyscale.
      8. Count pixels where the greyscale value is zero (identical pixels).
      9. accuracy = identical_pixels / total_pixels * 100.

    Returns:
        Formatted accuracy string such as "94.2%" on success, or None if
        Playwright cannot be initialised (e.g. browser not installed in the
        current environment).

    Note:
        The temporary HTML file is deleted in a finally block regardless of
        outcome.  No temp files are left on disk.
    """
    tmp_path: Optional[Path] = None
    try:
        # Write generated HTML to a named temporary file.
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".html",
            delete=False,
            encoding="utf-8",
        ) as tmp:
            tmp.write(html_source)
            tmp_path = Path(tmp.name)

        # Import inside the function so the server still starts if the
        # playwright package is present but browsers are not installed.
        from playwright.async_api import async_playwright  # noqa: PLC0415

        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True)
            page = await browser.new_page(
                viewport={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT}
            )
            await page.goto(tmp_path.as_uri(), wait_until="networkidle")
            screenshot_bytes: bytes = await page.screenshot(type="png", full_page=False)
            await browser.close()

        # Load the Playwright screenshot.
        rendered_img: Image.Image = Image.open(BytesIO(screenshot_bytes)).convert("RGB")
        render_w, render_h = rendered_img.size

        # Resize the reference image to exactly match the rendered dimensions
        # so the pixel arrays align for the diff operation.
        ref_resized: Image.Image = reference_image.resize(
            (render_w, render_h), Image.LANCZOS
        )

        # Pixel-by-pixel absolute difference across all channels.
        diff_img: Image.Image = ImageChops.difference(ref_resized, rendered_img)

        # Collapse RGB channels to a single greyscale channel.
        diff_grey = diff_img.convert("L")

        # Load pixel data as a flat sequence for counting.
        diff_pixels = list(diff_grey.getdata())
        total_pixels: int = len(diff_pixels)
        identical_pixels: int = sum(1 for p in diff_pixels if p == 0)

        accuracy: float = (identical_pixels / total_pixels) * 100.0
        return f"{accuracy:.1f}%"

    except ImportError:
        # Playwright package is installed but the async_api import failed —
        # treat as graceful degradation.
        return None
    except Exception:
        # Any browser launch or navigation error is non-fatal.
        return None
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# POST /api/generate
# ---------------------------------------------------------------------------


@app.post("/api/generate")
async def generate_code(
    request: Request,
    file: UploadFile = File(...),
    previous_code: Optional[str] = Form(None),
    update_prompt: Optional[str] = Form(None),
) -> JSONResponse:
    """
    Accept a UI screenshot and return generated HTML with a pixel-diff score.

    Form fields:
        file          — Image upload (PNG, JPG, or WEBP).
        previous_code — Existing HTML string from previous session state.
        update_prompt — Refinement request targeting changes to previous code.

    Workflow:
      1. Validate the uploaded file content-type.
      2. Read API credentials from environment variables.
      3. Compress the image with Pillow.
      4. Call the selected Oxlo vision model to generate HTML.
      5. Render the HTML in headless Chromium and compute a pixel-diff score.
      6. Return { code, accuracy_score }.

    Response body:
        {
            "code":           "<complete HTML document>",
            "accuracy_score": "94.2%" | null
        }

    accuracy_score is null when Playwright is unavailable or the render fails.
    """

    # ------------------------------------------------------------------
    # Step 1: IP-based rate limit check.
    # ------------------------------------------------------------------
    client_ip: str = request.client.host if request.client else "unknown"

    with _rate_limit_lock:
        current_count: int = _rate_limit_store.get(client_ip, 0)
        if current_count >= RATE_LIMIT_MAX_REQUESTS:
            raise HTTPException(
                status_code=429,
                detail="Session limit reached."
            )
        _rate_limit_store[client_ip] = current_count + 1

    # ------------------------------------------------------------------
    # Step 2: Validate uploaded file.
    # ------------------------------------------------------------------
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file must be an image (PNG, JPG, or WEBP).",
        )

    # ------------------------------------------------------------------
    # Step 4: Resolve API credentials.
    # ------------------------------------------------------------------
    api_key: Optional[str] = os.environ.get("OXLO_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="OXLO_API_KEY environment variable is not set.",
        )

    oxlo_client = OpenAI(api_key=api_key, base_url="https://api.oxlo.ai/v1")

    raw_bytes: bytes = await file.read()

    # Step 5: Compress and encode image for the vision API.
    image_b64, mime_type, reference_pil_image = compress_uploaded_image(raw_bytes)

    # Step 6: Generate HTML using the caller-specified vision model.
    # call_vision_model is synchronous and may call time.sleep() on a
    # concurrency retry.  Running it in the default thread-pool executor
    # keeps the event loop unblocked during the sleep.
    loop = asyncio.get_event_loop()
    generated_html: str = await loop.run_in_executor(
        None, call_vision_model, oxlo_client, image_b64, mime_type, previous_code, update_prompt
    )

    # Step 7: Render in headless Chromium and pixel-diff against the original.
    accuracy_score: Optional[str] = await render_html_and_diff(
        generated_html, reference_pil_image
    )

    return JSONResponse(
        content={"code": generated_html, "accuracy_score": accuracy_score}
    )


# ---------------------------------------------------------------------------
# Static file serving
# Must be mounted last so /api/* routes are matched before the catch-all.
# ---------------------------------------------------------------------------

_static_dir = Path(__file__).parent / "static"
_static_dir.mkdir(exist_ok=True)
app.mount("/", StaticFiles(directory=str(_static_dir), html=True), name="static")