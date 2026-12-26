import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types
from pydantic import BaseModel
import yt_dlp

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
HISTORY_FILE = BASE_DIR / "chat_history.json"

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

app = FastAPI(title="Fury Voice Assistant")

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")
    return genai.Client(api_key=api_key)


def play_on_youtube(query: str) -> dict[str, str]:
    """Find the top YouTube match using yt-dlp without requiring a desktop GUI."""
    search_url = f"https://www.youtube.com/results?search_query={quote_plus(query)}"
    opts = {
        "quiet": True,
        "skip_download": True,
        "no_warnings": True,
        "extract_flat": True,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(f"ytsearch1:{query}", download=False)
            entries = info.get("entries") or []
            if entries:
                video_id = entries[0].get("id")
                title = entries[0].get("title") or query
                if video_id:
                    return {
                        "title": title,
                        "watch_url": f"https://www.youtube.com/watch?v={video_id}",
                        "embed_url": f"https://www.youtube.com/embed/{video_id}",
                    }
    except Exception:
        pass

    return {
        "title": query,
        "watch_url": search_url,
        "embed_url": "",
    }


def current_time() -> str:
    """Return the current local date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def solve_math(expression: str) -> str:
    """Evaluate a basic arithmetic expression safely."""
    cleaned = expression.strip()
    if not re.fullmatch(r"[0-9+\-*/().%\s]+", cleaned):
        return "Unsupported math expression."
    try:
        result = eval(cleaned, {"__builtins__": {}}, {})
        return str(result)
    except Exception as exc:
        return f"Math error: {exc}"


def load_history() -> list[dict[str, str]]:
    if not HISTORY_FILE.exists():
        return []
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_history(messages: list[dict[str, str]]) -> None:
    try:
        HISTORY_FILE.write_text(json.dumps(messages[-100:], indent=2), encoding="utf-8")
    except Exception:
        pass


class ChatRequest(BaseModel):
    message: str


@app.get("/")
def index() -> FileResponse:
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found")
    return FileResponse(html_path)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/history")
def get_history() -> list[dict[str, str]]:
    return load_history()


@app.post("/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    text = req.message.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    lower = text.lower()
    if lower.startswith("play "):
        query = text[5:].strip()
        yt = play_on_youtube(query)
        reply = f"Playing **{yt['title']}**: {yt['watch_url']}"
        history = load_history()
        history.extend([{"role": "user", "content": text}, {"role": "assistant", "content": reply}])
        save_history(history)
        return {"reply": reply, "youtube": yt}

    if lower.startswith("calc ") or lower.startswith("math "):
        expr = text.split(" ", 1)[1]
        reply = f"{expr} = {solve_math(expr)}"
        history = load_history()
        history.extend([{"role": "user", "content": text}, {"role": "assistant", "content": reply}])
        save_history(history)
        return {"reply": reply}

    try:
        client = get_client()
        response = client.models.generate_content(
            model=MODEL,
            contents=text,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are Fury, a concise helpful assistant. "
                    f"Current time: {current_time()}."
                )
            ),
        )
        reply = response.text or "No response returned."
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    history = load_history()
    history.extend([{"role": "user", "content": text}, {"role": "assistant", "content": reply}])
    save_history(history)
    return {"reply": reply}


@app.post("/chat/stream")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    text = req.message.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    def event_generator():
        chunks: list[str] = []
        try:
            client = get_client()
            stream = client.models.generate_content_stream(
                model=MODEL,
                contents=text,
                config=types.GenerateContentConfig(
                    system_instruction="You are Fury, a concise helpful assistant."
                ),
            )
            for chunk in stream:
                part = getattr(chunk, "text", None)
                if part:
                    chunks.append(part)
                    yield part
        except Exception as exc:
            yield f"\n[Error: {exc}]"
        finally:
            full_reply = "".join(chunks).strip()
            if full_reply:
                history = load_history()
                history.extend(
                    [{"role": "user", "content": text}, {"role": "assistant", "content": full_reply}]
                )
                save_history(history)

    return StreamingResponse(event_generator(), media_type="text/plain; charset=utf-8")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)