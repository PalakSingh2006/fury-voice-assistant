"""Fury: say "Hey Fury", wait for "Yes?", then speak.

Setup (Command Prompt):
    pip install google-genai SpeechRecognition pyaudio pyttsx3 pywhatkit faster-whisper numpy requests pypdf faiss-cpu sentence-transformers
    setx GEMINI_API_KEY "your-key"
Open a NEW Command Prompt. Put any PDFs in a "docs" folder next to this file.
    python fury.py
The first run downloads the speech and embedding models.
"""
import csv
import datetime
import queue
import subprocess
import threading
import time
import webbrowser
from pathlib import Path

import faiss
import numpy as np
import re
import pyttsx3
import pywhatkit
import requests
import speech_recognition as sr
from faster_whisper import WhisperModel
from google import genai
from google.genai import types
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

MODEL = "gemini-3.8-flash"
BASE = Path(__file__).parent
client = genai.Client()
alerts: queue.Queue = queue.Queue()

whisper = WhisperModel("small", device="cpu", compute_type="int8")
embedder = SentenceTransformer("all-MiniLM-L6-v2")


# ---------- Your documents (RAG) ----------
def build_index():
    chunks = []
    for pdf in (BASE / "docs").glob("*.pdf"):
        text = " ".join(page.extract_text() or "" for page in PdfReader(pdf).pages)
        chunks += [f"[{pdf.name}] {text[i:i + 800]}" for i in range(0, len(text), 650)]
    if not chunks:
        return None, []
    vectors = embedder.encode(chunks, normalize_embeddings=True)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index, chunks


doc_index, doc_chunks = build_index()


# ---------- Tools ----------
def search_my_documents(question: str) -> str:
    """Find passages in the user's own PDFs."""
    if doc_index is None:
        return "No documents are loaded."
    query = embedder.encode([question], normalize_embeddings=True)
    _, ids = doc_index.search(query, min(4, len(doc_chunks)))
    return "\n\n".join(doc_chunks[i] for i in ids[0])


def play_on_youtube(query: str) -> str:
    """Play a song or video on YouTube."""
    pywhatkit.playonyt(query)
    return f"Playing {query}."


def solve_math(question: str) -> str:
    """Solve a maths problem by running Python code."""
    result = client.models.generate_content(
        model=MODEL,
        contents=f"Solve using code and explain briefly: {question}",
        config=types.GenerateContentConfig(
            tools=[types.Tool(code_execution=types.ToolCodeExecution())]),
    )
    print(result.text)
    return result.text


def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    found = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                         params={"name": city, "count": 1}, timeout=10).json()
    if not found.get("results"):
        return "City not found."
    place = found["results"][0]
    now = requests.get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": place["latitude"], "longitude": place["longitude"],
        "current": "temperature_2m,relative_humidity_2m,wind_speed_10m",
    }, timeout=10).json()["current"]
    return (f"{city}: {now['temperature_2m']} C, humidity "
            f"{now['relative_humidity_2m']}%, wind {now['wind_speed_10m']} km/h")


def set_timer(minutes: float, label: str) -> str:
    """Set a timer or reminder that goes off after some minutes."""
    timer = threading.Timer(minutes * 60, alerts.put, [f"Reminder: {label}"])
    timer.daemon = True
    timer.start()
    return f"Timer set for {minutes} minutes."


def save_note(note: str) -> str:
    """Save a note for later."""
    with open(BASE / "notes.txt", "a", encoding="utf-8") as file:
        file.write(f"{datetime.datetime.now():%d %b %H:%M} - {note}\n")
    return "Note saved."


def read_notes() -> str:
    """Read all saved notes."""
    path = BASE / "notes.txt"
    return path.read_text(encoding="utf-8") if path.exists() else "No notes yet."


def open_app(name: str) -> str:
    """Open notepad, calculator, paint, youtube, gmail or github."""
    apps = {"notepad": "notepad", "calculator": "calc", "paint": "mspaint"}
    sites = {"youtube": "https://youtube.com", "gmail": "https://mail.google.com",
             "github": "https://github.com"}
    key = name.lower()
    if key in apps:
        subprocess.Popen(apps[key])
    elif key in sites:
        webbrowser.open(sites[key])
    else:
        return "I am not allowed to open that."
    return f"Opened {name}."


chat = client.chats.create(model=MODEL, config=types.GenerateContentConfig(
    system_instruction=(
        "You are Fury, a voice assistant. Reply briefly in plain spoken English "
        "or Hinglish, matching the user. Use solve_math for calculations and "
        f"search_my_documents for the user's files. Today is {datetime.date.today()}."),
    tools=[search_my_documents, play_on_youtube, solve_math, get_weather,
           set_timer, save_note, read_notes, open_app],
))


# ---------- Voice ----------
def speak(text: str) -> None:
    print("Fury:", text)
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()
    engine.stop()


def transcribe(audio: sr.AudioData, **options) -> str:
    samples = np.frombuffer(audio.get_raw_data(16000, 2), dtype=np.int16)
    segments, _ = whisper.transcribe(samples.astype(np.float32) / 32768, **options)
    return " ".join(s.text for s in segments).strip()


def listen() -> str:
    recognizer = sr.Recognizer()
    with sr.Microphone(sample_rate=16000) as mic:
        recognizer.adjust_for_ambient_noise(mic, duration=0.3)
        print("Listening...")
        audio = recognizer.listen(mic, timeout=5, phrase_time_limit=20)
    return transcribe(audio)


def wait_for_wake_word() -> None:
    """Return when "Hey Fury" is heard, or when a timer goes off."""
    recognizer = sr.Recognizer()
    with sr.Microphone(sample_rate=16000) as mic:
        recognizer.adjust_for_ambient_noise(mic, duration=0.5)
        while alerts.empty():
            try:
                audio = recognizer.listen(mic, timeout=1, phrase_time_limit=3)
            except sr.WaitTimeoutError:
                continue
            heard = transcribe(audio, language="en", initial_prompt="Hey Fury")
            if re.search(r"\b(fury|furi|furry)\b", heard.lower()):
                return


def log(command: str, seconds: float) -> None:
    """Record response times for your project report."""
    with open(BASE / "metrics.csv", "a", newline="", encoding="utf-8") as file:
        csv.writer(file).writerow([command, round(seconds, 2)])


def main() -> None:
    speak("Fury is ready.")
    while True:
        try:
            wait_for_wake_word()
            if not alerts.empty():
                speak(alerts.get())
                continue
            speak("Yes?")
            command = listen()
            if not command:
                continue
            print("You:", command)
            if command.lower().strip(" .!") in {"goodbye", "exit", "stop listening"}:
                speak("Goodbye.")
                break
            start = time.time()
            reply = chat.send_message(command).text or "Done."
            log(command, time.time() - start)
            speak(reply)
        except sr.WaitTimeoutError:
            continue
        except KeyboardInterrupt:
            break
        except Exception as error:
            print("Error:", error)
            speak("Something went wrong.")


if __name__ == "__main__":
    main()