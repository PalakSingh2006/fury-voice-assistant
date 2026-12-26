# Fury: AI Voice Assistant

A chat and voice assistant built with FastAPI and the Gemini API.

## Features
- Streaming chat with saved history
- Voice input, spoken replies, and a "Hey Fury" wake phrase (Chrome)
- Plays YouTube videos, searches the web, tells the time, and solves maths

## Run Locally
```powershell
pip install -r requirements.txt
$env:GEMINI_API_KEY="your-key"
python app.py
