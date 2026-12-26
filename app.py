"""Fury web app. Run: python app.py  then use Chrome or Edge."""
import datetime
import threading
import webbrowser
from pathlib import Path
from urllib.parse import quote_plus

import pywhatkit
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, StreamingResponse
from google import genai
from google.genai import types
from pydantic import BaseModel

MODEL = "gemini-3.5-flash-lite"  # fastest option for chat
client = genai.Client()
app = FastAPI()


def play_on_youtube(query: str) -> str:
    """Play a song or video on YouTube."""
    pywhatkit.playonyt(query)
    return f"Playing {query}."


def search_web(query: str) -> str:
    """Open a Google search in the browser."""
    webbrowser.open(f"https://www.google.com/search?q={quote_plus(query)}")
    return "Search opened."


def get_time() -> str:
    """Get the local date and time."""
    return datetime.datetime.now().strftime("%A, %d %B %Y, %I:%M %p")


def solve_math(question: str) -> str:
    """Solve a hard maths problem by running code."""
    return client.models.generate_content(
        model=MODEL,
        contents=f"Solve using code, explain briefly: {question}",
        config=types.GenerateContentConfig(
            tools=[types.Tool(code_execution=types.ToolCodeExecution())]),
    ).text


class Turn(BaseModel):
    role: str
    text: str


class Message(BaseModel):
    text: str
    history: list[Turn] = []


@app.post("/chat")
def reply(message: Message):
    def stream():
        try:
            chat = client.chats.create(
                model=MODEL,
                history=[types.Content(role=t.role, parts=[types.Part(text=t.text)])
                         for t in message.history[-20:]],
                config=types.GenerateContentConfig(
                    system_instruction="You are Fury, a helpful assistant. Be concise. Use Markdown.",
                    thinking_config=types.ThinkingConfig(thinking_level="low"),
                    tools=[play_on_youtube, search_web, get_time, solve_math]))
            for chunk in chat.send_message_stream(message.text):
                if chunk.text:
                    yield chunk.text
        except Exception as error:
            yield f"Error: {error}"
    return StreamingResponse(stream(), media_type="text/plain; charset=utf-8")


@app.post("/transcribe")
async def transcribe(request: Request):
    audio = types.Part.from_bytes(data=await request.body(), mime_type="audio/wav")
    result = await client.aio.models.generate_content(
        model=MODEL,
        contents=["Transcribe this speech. Return only the words, nothing if silent.", audio])
    return {"text": (result.text or "").strip()}


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


if __name__ == "__main__":
    threading.Timer(1.5, webbrowser.open, ["http://127.0.0.1:8000"]).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)