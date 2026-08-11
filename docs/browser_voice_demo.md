# Free Browser Voice Demonstration

This document describes the browser-based voice demonstration for the AI Appointment Receptionist system. It enables interactive testing of speech recognition, stateful thread reuse, and speech synthesis against the existing FastAPI agent backend without external paid audio APIs or telephony infrastructure.

## Overview & Goal

The browser voice demonstration allows users to interact with the backend appointment receptionist using natural speech or typed text.

### Architectural Flow

1. User clicks **Start Speaking** (microphone access starts only on explicit click).
2. Browser Speech Recognition (`SpeechRecognition` / `webkitSpeechRecognition`) captures microphone audio.
3. Recognized transcript populates the text input box in real time.
4. User reviews or edits the recognized text transcript.
5. User clicks **Send** (or presses Enter).
6. Frontend calls `POST /agent/message` with JSON payload `{"message": text, "thread_id": currentThreadId}`.
7. Backend AI receptionist executes using the existing stateful LangGraph runtime, durable checkpointer, system prompt, and database tools.
8. Assistant text response is returned and appended to the chat transcript.
9. Browser Speech Synthesis (`speechSynthesis` / `SpeechSynthesisUtterance`) reads the assistant response aloud unless muted.

## Privacy & Security Boundaries

- **Local Web API Demo:** This is a browser demonstration and not a real telephone call or paid telephony integration.
- **Explicit Consent:** Microphone recording starts *only* after clicking **Start Speaking**. It never starts automatically.
- **Vendor Processing:** Browser speech recognition processing depends on the user's browser engine and may use the browser vendor's online speech service.
- **No Secret Exposure:** No API keys, database credentials, or server configuration variables are exposed to client JavaScript.
- **Text Input Fallback:** Microphone permissions are optional; text input and conversation sending are always available.

## Static Endpoint & URLs

The demonstration static assets are mounted in `app/main.py` at `/demo` using FastAPI `StaticFiles`.

- **Working Demo URL:** `http://127.0.0.1:8000/demo/`
- **HTML Document:** `static/demo/index.html`
- **Stylesheet:** `static/demo/style.css`
- **JavaScript Application:** `static/demo/app.js`

## Browser Compatibility & Fallbacks

- **Supported Browsers:** Full speech recognition and synthesis are natively supported in Google Chrome, Microsoft Edge, and Apple Safari.
- **Unsupported Browser Fallback:** In browsers without Web Speech recognition support (such as standard Firefox without voice flags), an alert banner informs the user and disables voice buttons while leaving full text input functionality active.
- **Permission Denied Fallback:** If microphone access is denied by the user, a clear alert banner explains how to grant permissions or use text input instead.

## Running & Verification

Start the FastAPI application:

```powershell
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/demo/` in your web browser.

Run automated static mount tests:

```powershell
$env:PYTHONPATH="."; .\.venv\Scripts\pytest tests/test_browser_demo.py -q
```
