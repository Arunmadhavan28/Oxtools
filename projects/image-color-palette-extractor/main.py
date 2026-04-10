import os, json, threading
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="Color Palette Extractor", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

RATE_LIMIT_MAX_REQUESTS = 5
_rate_limit_store: dict[str, int] = {}
_rate_limit_lock = threading.Lock()

client = OpenAI(api_key=os.environ.get("OXLO_API_KEY"), base_url="https://api.oxlo.ai/v1")

_SYSTEM_PROMPT = """You are a professional UI/UX designer and color theorist. Analyze the uploaded image and: (1) Extract the 5-8 dominant colors as exact HEX codes, (2) Identify the overall color mood (e.g. warm, cool, corporate, playful), (3) Suggest UI roles for each color (Primary, Secondary, Background, Text, Accent), (4) Provide a CSS :root variables snippet. Format output as clean markdown."""


class ToolRequest(BaseModel):
    payload: dict


@app.get("/api/oxtools")
async def serve_tool_manifest():
    manifest_path = Path(__file__).parent / "oxlo-manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail="Manifest not found")
    with open(manifest_path, "r", encoding="utf-8") as f:
        return JSONResponse(content=[json.load(f)])


@app.post("/api/generate")
async def generate(req: ToolRequest, request: Request) -> JSONResponse:
    client_ip = request.client.host if request.client else "unknown"
    with _rate_limit_lock:
        count = _rate_limit_store.get(client_ip, 0)
        if count >= RATE_LIMIT_MAX_REQUESTS:
            raise HTTPException(status_code=429, detail="Session limit reached.")
        _rate_limit_store[client_ip] = count + 1

    raw_b64 = req.payload.get("image_base64", "")
    b64 = raw_b64.split(",")[-1] if "," in raw_b64 else raw_b64

    try:
        res = client.chat.completions.create(
            model="kimi-k2.5",
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "text", "text": "Analyze this image and extract the color palette as instructed."},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
                ]},
            ],
            max_tokens=2048,
        )
        return JSONResponse(content={"result": res.choices[0].message.content or ""})
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Upstream error: {exc}") from exc


app.mount("/", StaticFiles(directory="static", html=True), name="static")
