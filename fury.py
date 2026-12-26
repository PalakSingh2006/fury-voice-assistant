import os
import re
import webbrowser
from datetime import datetime
from urllib.parse import quote_plus

import yt_dlp
from google import genai
from google.genai import types

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Run: $env:GEMINI_API_KEY=\"your_key\""
        )
    return genai.Client(api_key=api_key)


def play_on_youtube(query: str) -> str:
    """Find the top matching YouTube video with yt-dlp and open it in the browser."""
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
            if entries and entries[0].get("id"):
                video_id = entries[0]["id"]
                title = entries[0].get("title") or query
                url = f"https://www.youtube.com/watch?v={video_id}"
                webbrowser.open(url)
                return f"Playing {title}: {url}"
    except Exception as exc:
        fallback = f"https://www.youtube.com/results?search_query={quote_plus(query)}"
        webbrowser.open(fallback)
        return f"Could not resolve exact video ({exc}). Opened search: {fallback}"

    fallback = f"https://www.youtube.com/results?search_query={quote_plus(query)}"
    webbrowser.open(fallback)
    return f"No exact match found. Opened search: {fallback}"


def search_web(query: str) -> str:
    """Open a Google search in the default browser."""
    url = f"https://www.google.com/search?q={quote_plus(query)}"
    webbrowser.open(url)
    return f"Opened Google search for: {query}"


def solve_math(expression: str) -> str:
    """Evaluate a basic arithmetic expression safely."""
    cleaned = expression.strip()
    if not re.fullmatch(r"[0-9+\-*/().%\s]+", cleaned):
        return "Unsupported math expression."
    try:
        result = eval(cleaned, {"__builtins__": {}}, {})
        return f"{cleaned} = {result}"
    except Exception as exc:
        return f"Math error: {exc}"


def ask_fury(prompt: str, client: genai.Client) -> str:
    """Send a general question to Gemini."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=(
                "You are Fury, a direct, concise assistant. "
                f"Current local time: {now}."
            )
        ),
    )
    return response.text or "No response returned."


def main() -> None:
    print("Fury local CLI started. Type 'exit' or 'quit' to stop.")
    print("Commands: 'play <song>', 'search <query>', 'calc <expr>', or any question.")

    client = None
    try:
        client = get_client()
    except Exception as exc:
        print(f"Warning: {exc}")

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nFury: Bye.")
            break

        if not user_input:
            continue

        lower = user_input.lower()
        if lower in {"exit", "quit"}:
            print("Fury: Bye.")
            break

        if lower.startswith("play "):
            query = user_input[5:].strip()
            print("Fury:", play_on_youtube(query))
            continue

        if lower.startswith("search "):
            query = user_input[7:].strip()
            print("Fury:", search_web(query))
            continue

        if lower.startswith("calc ") or lower.startswith("math "):
            expr = user_input.split(" ", 1)[1].strip()
            print("Fury:", solve_math(expr))
            continue

        if client is None:
            try:
                client = get_client()
            except Exception as exc:
                print(f"Fury: {exc}")
                continue

        try:
            reply = ask_fury(user_input, client)
            print("Fury:", reply)
        except Exception as exc:
            print(f"Fury error: {exc}")


if __name__ == "__main__":
    main()