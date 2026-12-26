"""Fury web app: Gemini first, local Ollama model when Gemini's quota runs out."""
import json
import os
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from google import genai
from google.genai import types
from pydantic import BaseModel

GEMINI_MODEL = "gemini-3.5-flash-lite"
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2"

client = genai.Client()  # reads GEMINI_API_KEY from the environment
app = FastAPI()
STATIC = Path(__file__).parent / "static"

SYSTEM = """You are Fury, a capable, honest and friendly AI assistant, in the spirit of Claude.
- Follow the user's instructions completely. If a request is unclear, make a sensible assumption and say what it was.
- Match length to the question: short for simple questions, thorough for complex ones.
- Use Markdown: name the language in code blocks, use tables for comparisons, and short headings for long answers.
- For code, give working code and explain the key parts briefly.
- For maths, work step by step and check the answer.
- Never invent facts, links or sources. Say so when you are unsure.
- You cannot play music or control the user's device. For songs and videos, give a YouTube search link: https://www.youtube.com/results?search_query=... with the words URL-encoded."""


class Turn(BaseModel):
    role: str
    text: str


class Message(BaseModel):
    text: str
    history: list[Turn] = []


def gemini_stream(message: Message):
    chat = client.chats.create(
        model=GEMINI_MODEL,
        history=[types.Content(role=t.role, parts=[types.Part(text=t.text)])
                 for t in message.history[-40:]],
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM,
            thinking_config=types.ThinkingConfig(thinking_level="low"),
            tools=[types.Tool(google_search=types.GoogleSearch())]))
    for chunk in chat.send_message_stream(message.text):
        if chunk.text:
            yield chunk.text


def ollama_stream(message: Message):
    messages = [{"role": "system", "content": SYSTEM}]
    messages += [{"role": "assistant" if t.role == "model" else "user", "content": t.text}
                 for t in message.history[-40:]]
    messages.append({"role": "user", "content": message.text})
    with httpx.stream("POST", OLLAMA_URL, timeout=None, json={
            "model": OLLAMA_MODEL, "messages": messages, "stream": True}) as response:
        for line in response.iter_lines():
            if line:
                data = json.loads(line)
                if data.get("message", {}).get("content"):
                    yield data["message"]["content"]


def quota_error(error: Exception) -> bool:
    text = str(error)
    return "429" in text or "RESOURCE_EXHAUSTED" in text or "quota" in text.lower()


@app.post("/chat")
def reply(message: Message):
    def stream():
        try:
            yield from gemini_stream(message)
        except Exception as error:
            if quota_error(error):
                yield "*Gemini's daily limit is reached, so this answer is from your local model.*\n\n"
                try:
                    yield from ollama_stream(message)
                except Exception as local_error:
                    yield (f"Local model failed: {local_error}. "
                           "Check that Ollama is installed and running.")
            else:
                yield f"Error: {error}"
    return StreamingResponse(stream(), media_type="text/plain; charset=utf-8")


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))