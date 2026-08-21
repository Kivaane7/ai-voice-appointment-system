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


def test_demo_transcript_container_contract() -> None:
    """The browser demo must have one dedicated scrollable transcript container."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/")
        assert response.status_code == 200
        html = response.text
        assert html.count('id="chat-transcript"') == 1
        assert 'class="chat-transcript"' in html
        assert 'role="log"' in html
        assert 'aria-label="Conversation Transcript"' in html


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


def test_demo_js_real_web_call_uses_getusermedia_websocket_pcm_path() -> None:
    """WebSocket realtime fallback captures browser PCM and sends it to /voice/realtime."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        assert 'const REALTIME_VOICE_ENDPOINT = "/voice/realtime";' in js_text
        assert "navigator.mediaDevices.getUserMedia" in js_text
        assert "new WebSocket(realtimeWsUrl())" in js_text
        assert "binaryType = \"arraybuffer\"" in js_text
        assert "downsampleTo16k" in js_text
        assert "float32ToPcm16Bytes" in js_text
        assert "realtimeSocket.send(pcm16)" in js_text
        assert "AudioWorklet" in js_text or "audioWorklet" in js_text


def test_demo_js_real_web_call_prefers_webrtc_with_websocket_fallback() -> None:
    """Web Call tries WebRTC first while preserving WebSocket debug fallback."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        assert 'const WEBRTC_VOICE_OFFER_ENDPOINT = "/voice/webrtc/offer";' in js_text
        assert "new RTCPeerConnection()" in js_text
        assert "createOffer()" in js_text
        assert "setRemoteDescription" in js_text
        assert "startRealtimeWebSocketCall()" in js_text
        assert 'params.get("voiceTransport") === "websocket"' in js_text


def test_demo_js_reuses_microphone_stream_and_does_not_fallback_after_mic_failure() -> None:
    """Realtime fallback may reuse a live mic, but must not retry after mic acquisition fails."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        assert "function acquireRealtimeMicrophone(source, existingStream)" in js_text
        assert "mic_request_reused" in js_text
        assert "err.isMicrophoneAcquisitionError = true" in js_text
        assert "if (err && err.isMicrophoneAcquisitionError)" in js_text
        assert "return startRealtimeWebSocketCall(liveMicStream)" in js_text


def test_demo_js_webrtc_remote_audio_is_attached_played_and_sound_controlled() -> None:
    """WebRTC remote assistant audio must be a real playable audio element."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        ontrack_block = js_text.split("realtimePeerConnection.ontrack = function")[1].split("};")[0]
        assert "document.createElement(\"audio\")" in ontrack_block
        assert "document.body.appendChild(realtimeRemoteAudio)" in ontrack_block
        assert "realtimeRemoteAudio.playsInline = true" in ontrack_block
        assert "realtimeRemoteAudio.srcObject = event.streams[0]" in ontrack_block
        assert "attemptRealtimeRemoteAudioPlayback(\"webrtc_ontrack\")" in ontrack_block
        assert "function syncRealtimeRemoteAudioMute()" in js_text
        assert "function attemptRealtimeRemoteAudioPlayback(source)" in js_text
        assert "realtimeRemoteAudio.play()" in js_text
        assert "syncRealtimeRemoteAudioMute();" in js_text.split(
            "btnMute.addEventListener(\"click\""
        )[1]


def test_demo_js_real_web_call_surfaces_connection_and_audio_diagnostics() -> None:
    """WebRTC Web Call must not sit in silent CONNECTING without media proof."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        assert "realtimeStartInProgress" in js_text
        assert "realtimeDataChannel.onopen" in js_text
        assert "onconnectionstatechange" in js_text
        assert "oniceconnectionstatechange" in js_text
        assert "No microphone audio track was provided by the browser." in js_text
        assert "Microphone audio track is not live." in js_text
        assert "audio_track_received" in js_text
        assert "first_audio_frame_received" in js_text
        assert "audio_frames_received" in js_text
        assert "audio_track_ended" in js_text


def test_demo_js_browser_voice_fallback_reports_capture_failures() -> None:
    """Browser SpeechRecognition fallback must expose no-speech/capture/network failures."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        error_handler = js_text.split("instance.onerror = function")[1].split("};")[0]
        restart_handler = js_text.split("recognition.start(); } catch (err)")[1].split(
            "}"
        )[0]
        assert 'event.error === "no-speech"' in error_handler
        assert "No speech detected" in error_handler
        assert 'event.error === "audio-capture"' in error_handler
        assert "Microphone unavailable" in error_handler
        assert 'event.error === "network"' in error_handler
        assert "Browser speech service unavailable" in error_handler
        assert "Speech recognition restart failed:" in restart_handler


def test_demo_js_real_web_call_plays_server_audio_without_speechsynthesis() -> None:
    """The real Web Call path plays server PCM chunks, not browser speech synthesis."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        real_block = js_text.split("function handleRealtimeVoiceEvent(event)")[1].split(
            "function cancelAssistantSpeechForBargeIn()"
        )[0]
        assert "response.audio.delta" in real_block
        assert "playRealtimeAudioDelta(event)" in real_block
        assert "createBufferSource" in js_text
        assert "speechSynthesis" not in real_block


def test_demo_js_realtime_playback_is_generation_guarded() -> None:
    """Browser rejects stale audio and clears old playback on cancellation."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        assert "let currentAudioGenerationId = null;" in js_text
        assert "function stopRealtimePlaybackForGeneration(generationId)" in js_text
        assert "event.generation_id !== currentAudioGenerationId" in js_text
        assert 'event.type === "response.cancelled"' in js_text
        assert 'event.type === "barge_in.detected"' in js_text
        assert "function invalidateRealtimeGeneration(generationId)" in js_text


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


def test_demo_js_scrolls_transcript_after_messages() -> None:
    """Verify new messages scroll the transcript container, not the whole page."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        assert "function scrollTranscriptToLatest()" in js_text
        assert 'chatTranscript.closest(".chat-section")' in js_text
        assert "scrollTarget.scrollTop = scrollTarget.scrollHeight" in js_text
        assert "window.requestAnimationFrame(function ()" in js_text
        assert "window.setTimeout(function ()" in js_text
        assert "window.scrollTo" not in js_text


def test_demo_js_keeps_voice_review_visible_while_listening() -> None:
    """Live voice transcription must stay visible during capture and review."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        assert "function resetVoiceReviewForListening()" in js_text
        assert "Listening" in js_text
        assert "your words will appear here for review before sending" in js_text
        assert 'which === "listening" || which === "transcript"' in js_text
        assert "showVoiceTranscriptReview();" in js_text
        assert "No speech was captured. Click Start Speaking to try again." in js_text
        assert "setTranscriptActionAvailability(false);" in js_text


def test_demo_js_restores_chat_focus_after_request_reset() -> None:
    """Chat sends return focus to input without stealing focus from voice flows."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        assert "function focusMessageInputIfChatReady()" in js_text
        assert "focusMessageInputIfChatReady();" in js_text.split(
            "function resetRequestState()"
        )[1].split("  function clearVoiceTimers()")[0]
        focus_block = js_text.split("function focusMessageInputIfChatReady()")[1].split(
            "  function setStatus"
        )[0]
        assert 'currentMode !== "chat"' in focus_block
        assert "isListening" in focus_block
        assert "manualListening" in focus_block
        assert 'currentVoiceChannel === "phone"' in focus_block
        assert "messageInput.focus();" in focus_block


def test_demo_js_enter_key_sends_once_through_guarded_send_path() -> None:
    """Enter prevents the browser submit and uses the same duplicate guard."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        keydown_block = js_text.split('messageInput.addEventListener("keydown"')[1].split("});")[0]
        submit_block = js_text.split('chatForm.addEventListener("submit"')[1].split("});")[0]
        assert "e.preventDefault();" in keydown_block
        assert keydown_block.count("sendMessage(") == 1
        assert submit_block.count("sendMessage(") == 1
        assert "if (!trimmed || isSending) return;" in js_text


def test_demo_js_speech_recognition_does_not_auto_send() -> None:
    """Verify speech recognition onresult populates input without auto-sending."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        # Ensure onresult populates messageInput.value and does NOT invoke sendMessage directly in onresult
        onresult_block = js_text.split("instance.onresult = function")[1].split("};")[0]
        assert "messageInput.value = voiceFinalTranscriptBuffer" in onresult_block
        assert "sendMessage(" not in onresult_block


def test_demo_js_accumulates_multi_segment_voice_transcript_without_auto_send() -> None:
    """Final speech chunks are accumulated for user review, not sent automatically."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        onresult_block = js_text.split("instance.onresult = function")[1].split("};")[0]
        assert "voiceFinalTranscriptBuffer" in js_text
        assert "voiceFinalTranscriptBuffer + \" \" + finalTranscript" in onresult_block
        assert "messageInput.value = voiceFinalTranscriptBuffer" in onresult_block
        assert "voiceTranscriptText.textContent = voiceFinalTranscriptBuffer" in onresult_block
        assert "sendMessage(" not in onresult_block


def test_demo_js_voice_lifecycle_timeout_restart_and_cleanup_contracts() -> None:
    """Web Voice has bounded manual listening and clears stale transcript state."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        assert "const VOICE_LISTENING_TIMEOUT_MS = 45000;" in js_text
        assert "manualListening = true;" in js_text
        assert "manualListening = false;" in js_text
        assert "function clearVoiceTimers()" in js_text
        assert "function resetVoiceTranscriptBuffers()" in js_text
        assert "function stopRecognitionFor(reason)" in js_text
        assert "function armVoiceListeningTimeout()" in js_text
        assert "if (manualListening && !isSending)" in js_text
        assert 'stopRecognitionFor("send");' in js_text
        assert 'stopRecognitionFor("new-conversation");' in js_text


def test_demo_start_speaking_cancels_tts_before_recognition() -> None:
    """Explicit Start Speaking supports controlled barge-in without auto-listening."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        assert "let isAssistantSpeaking = false;" in js_text
        assert "function cancelAssistantSpeechForBargeIn()" in js_text
        assert "window.speechSynthesis.cancel();" in js_text.split(
            "function cancelAssistantSpeechForBargeIn()"
        )[1].split("  function initSpeechRecognition()")[0]
        start_block = js_text.split("function startSpeaking()")[1].split("  /*")[0]
        assert "cancelAssistantSpeechForBargeIn();" in start_block
        assert start_block.index("cancelAssistantSpeechForBargeIn();") < start_block.index(
            "recognition.start();"
        )
        assert "if (isListening) return;" in start_block
        assert "resetVoiceTranscriptBuffers();" in start_block
        assert "sendMessage(" not in start_block


def test_demo_new_conversation_clears_tts_and_speaking_state() -> None:
    """New Conversation cancels speech synthesis and clears assistant-speaking state."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        reset_block = js_text.split("function resetConversation()")[1].split(
            "  /*"
        )[0]
        assert "window.speechSynthesis.cancel();" in reset_block
        assert "isAssistantSpeaking = false;" in reset_block
        assert 'stopRecognitionFor("new-conversation");' in reset_block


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
        assert "function showUnsupportedWarning()" in js_text
        assert "function showMicrophonePermissionWarning()" in js_text
        assert "function clearMicrophonePermissionWarning()" in js_text
        assert "bannerUnsupported.hidden = false;" in js_text
        assert "bannerUnsupported.hidden = true;" in js_text
        assert "bannerPermission.hidden = false;" in js_text
        assert 'event.error === "not-allowed"' in js_text
        assert 'event.error === "service-not-allowed"' in js_text


def test_demo_permission_banner_not_shown_initially() -> None:
    """Permission denied must not appear until the browser reports a permission error."""

    app = create_app()
    with TestClient(app) as client:
        html_response = client.get("/demo/")
        js_response = client.get("/demo/app.js")
        assert html_response.status_code == 200
        assert js_response.status_code == 200
        assert 'id="banner-permission" class="alert-banner alert-danger" hidden' in html_response.text
        assert "clearMicrophonePermissionWarning();" in js_response.text


def test_demo_permission_warning_only_for_permission_errors() -> None:
    """Permission banner is tied to actual SpeechRecognition permission errors."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        error_handler = js_text.split("instance.onerror = function")[1].split("};")[0]
        assert "showMicrophonePermissionWarning();" in error_handler
        assert 'event.error === "not-allowed" || event.error === "service-not-allowed"' in error_handler


def test_demo_successful_recognition_clears_permission_warning() -> None:
    """Recognition start clears a stale permission-denied banner."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        onstart_block = js_text.split("instance.onstart = function")[1].split("};")[0]
        assert "clearMicrophonePermissionWarning();" in onstart_block


def test_demo_text_input_available_when_stt_unsupported() -> None:
    """Unsupported STT disables speech controls while preserving text chat."""

    app = create_app()
    with TestClient(app) as client:
        html_response = client.get("/demo/")
        js_response = client.get("/demo/app.js")
        assert html_response.status_code == 200
        assert js_response.status_code == 200
        html = html_response.text
        js_text = js_response.text
        unsupported_block = js_text.split("if (!SpeechRecognition)")[1].split("return null;")[0]
        assert "setSpeechRecognitionAvailable(false);" in unsupported_block
        assert "btnStartSpeaking.disabled = true;" in unsupported_block
        assert "btnStopListening.disabled = true;" in unsupported_block
        assert 'id="message-input"' in html
        assert 'id="btn-send"' in html


def test_demo_ui_loading_indicator_rules() -> None:
    """Verify app.js ensures loading indicator is hidden on init and reset in finally."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js_text = response.text
        assert "function setLoading(isLoading)" in js_text
        assert "function resetRequestState()" in js_text
        assert "setLoading(false);" in js_text
        assert "setLoading(true);" in js_text
        assert 'loadingIndicator.setAttribute("aria-hidden", String(!isLoading))' in js_text
        assert "resetRequestState();" in js_text


def test_demo_loading_indicator_hidden_in_initial_html() -> None:
    """The thinking indicator starts hidden before JavaScript runs."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/")
        assert response.status_code == 200
        assert 'id="loading-indicator" class="loading-bar" hidden aria-hidden="true"' in response.text


def test_demo_css_preserves_useful_transcript_height_on_laptops() -> None:
    """CSS keeps the transcript as the primary scroll container on common laptops."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/style.css")
        assert response.status_code == 200
        css_text = response.text
        assert ".chat-section" in css_text
        assert "min-height: 0;" in css_text
        assert "overflow-y: auto;" in css_text
        assert "@media (max-height: 820px)" in css_text
        assert "horizontal" not in css_text.lower()


def test_demo_route_without_trailing_slash() -> None:
    """GET /demo redirects to /demo/ or serves index.html."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo", follow_redirects=True)
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]


def test_demo_diagnostics_panel_exposes_stt_and_tts_provider_slots() -> None:
    """The readiness diagnostics panel shows the active STT/TTS provider without paths."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/")
        assert response.status_code == 200
        html = response.text
        assert 'id="diag-stt-provider"' in html
        assert 'id="diag-tts-provider"' in html
        assert 'id="voice-interim"' in html


def test_demo_js_renders_partial_transcript_without_appending_a_chat_message() -> None:
    """Partial transcripts update the interim live-preview element only, never appendMessage."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js = response.text
        assert '"transcript.partial"' in js
        partial_branch = js.split('"transcript.partial"')[1].split('"transcript.final"')[0]
        assert "voiceInterim" in partial_branch
        assert "appendMessage" not in partial_branch


def test_demo_js_fetches_voice_provider_status() -> None:
    """The demo UI calls the safe provider-status endpoint for readiness diagnostics."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        assert response.status_code == 200
        js = response.text
        assert "/voice/providers/status" in js
        assert "refreshVoiceProviderStatus" in js


def test_chat_speech_synthesis_does_not_speak_while_web_call_is_active() -> None:
    """TEST 1: while a Web Call (WebRTC or WebSocket realtime transport) is
    the active assistant-audio owner, Chat's browser speechSynthesis must
    be gated off - it must never also read the same reply aloud through an
    independent, unsynchronized path."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        js = response.text
        speak_response_block = js.split("function speakResponse(text)")[1].split("\n  }\n")[0]
        assert "realtimeActive" in speak_response_block
        assert 'audioOwner === "WEBRTC"' in speak_response_block
        assert (
            'if (isMuted || !("speechSynthesis" in window) || realtimeActive '
            '|| audioOwner === "WEBRTC") {'
            in speak_response_block
        )


def test_voice_to_chat_stops_webrtc_playback_before_chat_resumes() -> None:
    """TEST 2: switching from Voice to Chat must stop the active Web Call
    (flushing queued playback and clearing the remote WebRTC audio
    element) before Chat is shown, so the old call can never keep
    speaking in the background."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        js = response.text
        switch_mode_block = js.split("function switchMode(mode)")[1].split("\n  }\n")[0]
        assert 'if (mode === "chat")' in switch_mode_block
        assert "stopRealtimeWebCall()" in switch_mode_block
        assert 'audioOwner = "NONE"' in switch_mode_block
        assert 'audioOwner = "CHAT"' in switch_mode_block


def test_voice_to_chat_preserves_thread_id_while_stopping_playback() -> None:
    """TEST 2b: switching Voice -> Chat must stop WebRTC playback/transport
    without ever touching the shared conversation thread - stopRealtimeWebCall()
    tears down transport-only state and must never reset currentThreadId, so
    Chat continues the same conversation rather than starting a new one."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        js = response.text
        def _function_body(marker: str) -> str:
            after = js.split(marker, 1)[1]
            next_fn = after.find("\n  function ")
            next_async_fn = after.find("\n  async function ")
            candidates = [pos for pos in (next_fn, next_async_fn) if pos != -1]
            end = min(candidates) if candidates else len(after)
            return after[:end]

        stop_block = _function_body("function stopRealtimeWebCall()")
        assert "currentThreadId = " not in stop_block
        switch_mode_block = _function_body("function switchMode(mode)")
        assert "currentThreadId = " not in switch_mode_block


def _js_function_body(js: str, marker: str) -> str:
    after = js.split(marker, 1)[1]
    next_fn = after.find("\n  function ")
    next_async_fn = after.find("\n  async function ")
    candidates = [pos for pos in (next_fn, next_async_fn) if pos != -1]
    end = min(candidates) if candidates else len(after)
    return after[:end]


def test_audio_owner_state_machine_covers_all_required_transitions() -> None:
    """The explicit audioOwner state machine (NONE/CHAT/WEBRTC) must govern
    every transition point: Voice Web Call becoming active claims WEBRTC,
    Voice->Chat clears it and hands ownership to CHAT (with a defensive
    speechSynthesis resume() in case Chrome left the engine paused from
    the old call), Chat->Voice clears back to NONE before WebRTC starts,
    Stop Web Call releases WEBRTC ownership, and speakResponse refuses to
    speak whenever WEBRTC currently owns audio."""

    app = create_app()
    with TestClient(app) as client:
        js = client.get("/demo/app.js").text

        assert 'let audioOwner = "NONE";' in js

        webrtc_start_block = _js_function_body(js, "async function startRealtimeWebRtcCall")
        assert 'audioOwner = "WEBRTC"' in webrtc_start_block

        switch_mode_block = _js_function_body(js, "function switchMode(mode)")
        assert 'audioOwner = "NONE"' in switch_mode_block
        assert 'audioOwner = "CHAT"' in switch_mode_block
        # Resume-after-paused defense must run on the Voice -> Chat path,
        # before Chat claims ownership.
        assert "speechSynthesis.paused" in switch_mode_block
        assert "speechSynthesis.resume()" in switch_mode_block
        none_index = switch_mode_block.index('audioOwner = "NONE"')
        chat_index = switch_mode_block.index('audioOwner = "CHAT"')
        resume_index = switch_mode_block.index("speechSynthesis.resume()")
        assert none_index < resume_index < chat_index

        barge_in_block = _js_function_body(js, "function cancelAssistantSpeechForBargeIn()")
        assert 'audioOwner = "NONE"' in barge_in_block

        stop_block = _js_function_body(js, "function stopRealtimeWebCall()")
        assert 'audioOwner === "WEBRTC"' in stop_block
        assert 'audioOwner = "NONE"' in stop_block

        speak_response_block = _js_function_body(js, "function speakResponse(text)")
        assert 'audioOwner === "WEBRTC"' in speak_response_block
        assert "speechSynthesis.paused" in speak_response_block
        assert "speechSynthesis.resume()" in speak_response_block


def test_chat_tts_lifecycle_instrumentation_present() -> None:
    """speakResponse must emit safe (no response text), structured
    lifecycle diagnostics at every stage - requested/skipped (with a
    reason)/started/ended/error - so a real human test can determine
    exactly where audio is being lost without guessing."""

    app = create_app()
    with TestClient(app) as client:
        js = client.get("/demo/app.js").text
        speak_response_block = _js_function_body(js, "function speakResponse(text)")
        assert '"chat_tts_requested"' in speak_response_block
        assert '"chat_tts_skipped"' in speak_response_block
        assert '"chat_tts_started"' in speak_response_block
        assert '"chat_tts_ended"' in speak_response_block
        assert '"chat_tts_error"' in speak_response_block
        # No response text is ever passed into these log calls.
        assert "chat_tts_started\", text" not in speak_response_block
        assert "chat_tts_requested\", text" not in speak_response_block


def test_chat_to_voice_cancels_speech_synthesis_before_webrtc_starts() -> None:
    """TEST 3: starting Web Call from Chat (Start Speaking / Web call
    button) must cancel any in-flight browser speechSynthesis first, so
    Chat's voice can never keep talking over the new Kokoro/WebRTC audio."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        js = response.text
        assert "function cancelAssistantSpeechForBargeIn()" in js
        cancel_block = js.split("function cancelAssistantSpeechForBargeIn()")[1].split("\n  }\n")[0]
        assert "window.speechSynthesis.cancel()" in cancel_block
        start_speaking_block = js.split("async function startSpeaking()")[1].split("\n  }\n")[0]
        # cancelAssistantSpeechForBargeIn() must run before startRealtimeWebCall().
        cancel_pos = start_speaking_block.find("cancelAssistantSpeechForBargeIn()")
        start_call_pos = start_speaking_block.find("startRealtimeWebCall()")
        assert cancel_pos != -1 and start_call_pos != -1
        assert cancel_pos < start_call_pos


def test_stop_web_call_leaves_no_orphan_remote_audio() -> None:
    """TEST 4: Stop Web Call must flush queued playback and pause/clear/
    remove the remote WebRTC audio element - no remote audio may continue
    playing after the call is stopped."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        js = response.text
        stop_block = js.split("function stopRealtimeWebCall()")[1].split("\n  }\n")[0]
        assert "stopRealtimePlaybackForGeneration()" in stop_block
        assert "realtimeRemoteAudio.pause()" in stop_block
        assert "realtimeRemoteAudio.srcObject = null" in stop_block
        assert "realtimeRemoteAudio.remove()" in stop_block
        assert "realtimePeerConnection.close()" in stop_block


def test_new_conversation_clears_all_playback_systems() -> None:
    """TEST 5: New Conversation must cancel speechSynthesis and stop the
    Web Call (which itself flushes Web Audio and the remote WebRTC track) -
    every assistant-audio system is cleared, not just one."""

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/demo/app.js")
        js = response.text
        reset_block = js.split("function resetConversation()")[1].split("\n  }\n")[0]
        assert "window.speechSynthesis.cancel()" in reset_block
        assert "stopRealtimeWebCall()" in reset_block


def test_webrtc_response_audio_delta_has_no_web_audio_duplicate_path() -> None:
    """TEST 6: regression lock for the double-playback fix - the WebRTC
    transport must never route RESPONSE_AUDIO_DELTA payloads over the data
    channel (where playRealtimeAudioDelta() would decode and play them a
    second time via Web Audio, overlapping the native RTP track)."""

    webrtc_source = (
        Path(__file__).resolve().parent.parent / "app" / "voice" / "webrtc.py"
    ).read_text(encoding="utf-8")
    send_event_block = webrtc_source.split("async def send_event(self, event: VoiceEvent) -> None:")[1]
    send_event_block = send_event_block.split("\n    async def send_audio")[0]
    assert "await self.send_audio(event)" in send_event_block
    assert "return" in send_event_block
    # The generic data-channel .send() call must come AFTER the early
    # return for RESPONSE_AUDIO_DELTA, so it's unreachable for that event.
    return_pos = send_event_block.find("return")
    generic_send_pos = send_event_block.find("self._data_channel.send(")
    assert return_pos != -1 and generic_send_pos != -1
    assert return_pos < generic_send_pos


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
