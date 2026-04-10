import os
import json
import threading
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="API Change Analyzer", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

RATE_LIMIT_MAX_REQUESTS: int = 5
_rate_limit_store: dict[str, int] = {}
_rate_limit_lock: threading.Lock = threading.Lock()

# Initialize OpenAI Client
client = OpenAI(
    api_key=os.environ.get("OXLO_API_KEY"),
    base_url="https://api.oxlo.ai/v1",
)

_SYSTEM_PROMPT = """You are a Senior API Architect. Compare the provided old and new API schemas. Output structured markdown with: a summary of differences, a list of breaking changes, and a list of deprecations."""

class ToolRequest(BaseModel):
    payload: dict

# ---------------------------------------------------------------------------
# Discovery Endpoint (Required for Next.js UI to find this tool)
# ---------------------------------------------------------------------------
@app.get("/api/oxtools")
async def serve_tool_manifest():
    """Discovery endpoint for the Oxlo UI to find this tool."""
    manifest_path = Path(__file__).parent / "oxlo-manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail="Manifest not found")
    
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    # The UI registry expects a list format
    return JSONResponse(content=[data])

# ---------------------------------------------------------------------------
# Main Tool Execution Endpoint
# ---------------------------------------------------------------------------
@app.post("/api/generate")
async def generate(req: ToolRequest, request: Request) -> JSONResponse:
    client_ip: str = request.client.host if request.client else "unknown"

    with _rate_limit_lock:
        count = _rate_limit_store.get(client_ip, 0)
        if count >= RATE_LIMIT_MAX_REQUESTS:
            raise HTTPException(status_code=429, detail="Session limit reached.")
        _rate_limit_store[client_ip] = count + 1

    user_text = "\n\n".join(f"[{k.upper()}]\n{v}" for k, v in req.payload.items() if v)

    try:
        response = client.chat.completions.create(
            model="deepseek-r1-0528",
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ],
            max_tokens=2048,
        )
        return JSONResponse(content={"result": response.choices[0].message.content or ""})
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Upstream error: {exc}") from exc


app.mount("/", StaticFiles(directory="static", html=True), name="static")