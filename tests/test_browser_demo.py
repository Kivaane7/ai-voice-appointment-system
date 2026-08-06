"""Unit tests for the browser voice demo static mount and client security boundaries."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


def test_demo_index_returns_200_and_html() -> None:
    """GET /demo/ returns the interactive demo HTML page."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "AI Appointment Receptionist" in response.text
        assert "Start Speaking" in response.text
        assert "New Conversation" in response.text


def test_demo_required_ui_controls_exist() -> None:
    """GET /demo/ contains all required interactive UI controls and element IDs."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/")
        assert response.status_code == 200
        html = response.text
        required_elements = [
            'id="status-indicator"',
            'id="status-text"',
            'id="btn-start-speaking"',
            'id="btn-stop-listening"',
            'id="btn-send"',
            'id="btn-mute"',
            'id="btn-new-chat"',
            'id="message-input"',
            'id="chat-transcript"',
            'id="banner-unsupported"',
            'id="banner-permission"',
            'id="loading-indicator"',
        ]
        for element in required_elements:
            assert element in html, f"Missing element {element} in index.html"


def test_demo_static_stylesheet() -> None:
    """GET /demo/style.css returns the CSS stylesheet."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/style.css")
        assert response.status_code == 200
        assert "text/css" in response.headers["content-type"]
        assert "--bg-color" in response.text


def test_demo_static_javascript() -> None:
    """GET /demo/app.js returns the client JavaScript file."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        assert "javascript" in response.headers["content-type"]
        assert 'const AGENT_MESSAGE_ENDPOINT = "/agent/message";' in response.text
        assert "SpeechRecognition" in response.text


def test_demo_js_sessionstorage_handling() -> None:
    """Verify app.js reads, stores, and removes thread_id via sessionStorage."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        assert 'sessionStorage.getItem("appointment_thread_id")' in js_text or "sessionStorage.getItem(STORAGE_KEY_THREAD)" in js_text
        assert 'sessionStorage.setItem("appointment_thread_id"' in js_text or "sessionStorage.setItem(STORAGE_KEY_THREAD" in js_text
        assert 'sessionStorage.removeItem("appointment_thread_id"' in js_text or "sessionStorage.removeItem(STORAGE_KEY_THREAD" in js_text


def test_demo_js_speech_recognition_does_not_auto_send() -> None:
    """Verify speech recognition onresult populates input without auto-sending."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        # Ensure onresult populates messageInput.value and does NOT invoke sendMessage directly in onresult
        onresult_block = js_text.split("instance.onresult = function")[1].split("};")[0]
        assert "messageInput.value = finalTranscript" in onresult_block
        assert "sendMessage(" not in onresult_block


def test_demo_js_uses_text_content_for_messages() -> None:
    """Verify app.js uses textContent for message rendering to prevent XSS."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        assert "textDiv.textContent = text" in js_text
        assert "senderDiv.textContent = sender" in js_text
        assert "innerHTML" not in js_text


def test_demo_js_abort_controller_and_duplicate_prevention() -> None:
    """Verify app.js uses AbortController and isSending duplicate submission guard."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        assert "new AbortController()" in js_text
        assert "signal: controller.signal" in js_text
        assert "isSending" in js_text


def test_demo_ui_state_banner_rules() -> None:
    """Verify app.js enforces mutual exclusion and clearing of alert banners."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        assert "bannerPermission.hidden = true;" in js_text
        assert 'event.error === "not-allowed"' in js_text
        assert "bannerUnsupported.hidden" in js_text


def test_demo_ui_loading_indicator_rules() -> None:
    """Verify app.js ensures loading indicator is hidden on init and reset in finally."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        assert "loadingIndicator.hidden = true;" in js_text
        assert 'loadingIndicator.setAttribute("aria-hidden", "true")' in js_text


def test_demo_route_without_trailing_slash() -> None:
    """GET /demo redirects to /demo/ or serves index.html."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo", follow_redirects=True)
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]


def test_no_secrets_or_model_urls_in_static_files() -> None:
    """Verify static browser files contain no API keys, db details, .env or Google model URLs."""

    demo_dir = Path(__file__).resolve().parent.parent / "static" / "demo"
    forbidden_patterns = [
        "GOOGLE_API_KEY",
        "DATABASE_URL",
        "generativelanguage.googleapis.com",
        "gemini-",
        "postgres://",
        "postgresql://",
        ".env",
    ]

    for file_path in demo_dir.glob("*"):
        if file_path.is_file():
            content = file_path.read_text(encoding="utf-8")
            for pattern in forbidden_patterns:
                assert pattern not in content, (
                    f"Forbidden pattern '{pattern}' found in static file {file_path.name}"
                )
