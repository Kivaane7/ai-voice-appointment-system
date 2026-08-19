/**
 * Techorin AI Appointment Assistant — Client Application
 * Channel: Chat + Browser Web Voice (Phone Call: future)
 * Backend: POST /agent/message (relative URL only)
 * All dynamic content rendered via textContent only.
 */

(function () {
  "use strict";

  /* ── Constants ─────────────────────────────────────────── */
  const STORAGE_KEY_THREAD = "appointment_thread_id";
  const STORAGE_KEY_TRANSCRIPT = "appointment_chat_transcript";
  const REQUEST_TIMEOUT_MS = 30000;
  const VOICE_LISTENING_TIMEOUT_MS = 45000;
  const AGENT_MESSAGE_ENDPOINT = "/agent/message";
  const REALTIME_VOICE_ENDPOINT = "/voice/realtime";
  const WEBRTC_VOICE_OFFER_ENDPOINT = "/voice/webrtc/offer";
  const REALTIME_SAMPLE_RATE = 16000;

  /* ── Application State ──────────────────────────────────── */
  let currentThreadId = null;
  let isListening = false;
  let isMuted = false;
  let isSending = false;
  let recognition = null;
  let manualListening = false;
  let isAssistantSpeaking = false;
  let voiceFinalTranscriptBuffer = "";
  let voiceRestartTimer = null;
  let voiceListeningTimeout = null;
  let currentMode = "chat";       // "chat" | "voice"
  let currentVoiceChannel = "web"; // "web" | "phone"
  let realtimeSocket = null;
  let realtimePeerConnection = null;
  let realtimeDataChannel = null;
  let realtimeRemoteAudio = null;
  let realtimeVoiceSessionId = null;
  let realtimeTransportConnectionId = null;
  let realtimeMediaStream = null;
  let realtimeAudioContext = null;
  let realtimeProcessor = null;
  let realtimeSource = null;
  let realtimeSequence = 0;
  let realtimeActive = false;
  let realtimeTransport = null; // "webrtc" | "websocket" | null
  let realtimeStartInProgress = false;
  let currentAudioGenerationId = null;
  let cancelledAudioGenerationIds = Object.create(null);
  let queuedAudioSources = [];

  /* ── DOM — Header ───────────────────────────────────────── */
  const statusIndicator = document.getElementById("status-indicator");
  const statusText = document.getElementById("status-text");

  /* ── DOM — Banners ──────────────────────────────────────── */
  const bannerUnsupported = document.getElementById("banner-unsupported");
  const bannerPermission = document.getElementById("banner-permission");

  /* ── DOM — Mode Tabs ─────────────────────────────────────── */
  const tabChat = document.getElementById("tab-chat");
  const tabVoice = document.getElementById("tab-voice");
  const viewChat = document.getElementById("view-chat");
  const viewVoice = document.getElementById("view-voice");

  /* ── DOM — Chat View ─────────────────────────────────────── */
  const chatTranscript = document.getElementById("chat-transcript");
  const chatScrollContainer = chatTranscript ? chatTranscript.closest(".chat-section") : null;
  const quickStartChips = document.getElementById("quick-start-chips");
  const loadingIndicator = document.getElementById("loading-indicator");
  const chatForm = document.getElementById("chat-form");
  const messageInput = document.getElementById("message-input");
  const btnSend = document.getElementById("btn-send");
  const btnStartSpeaking = document.getElementById("btn-start-speaking");
  const voiceInterim = document.getElementById("voice-interim");

  /* ── DOM — Voice View ─────────────────────────────────────── */
  const btnVoiceChannelWeb = document.getElementById("btn-voice-channel-web");
  const btnVoiceChannelPhone = document.getElementById("btn-voice-channel-phone");
  const panelWebVoice = document.getElementById("panel-web-voice");
  const panelPhoneCall = document.getElementById("panel-phone-call");

  const voiceOrb = document.getElementById("voice-orb");
  const voiceStateTitle = document.getElementById("voice-state-title");
  const voiceStateSub = document.getElementById("voice-state-sub");

  const voiceTranscriptBox = document.getElementById("voice-transcript-box");
  const voiceTranscriptText = document.getElementById("voice-transcript-text");
  const btnSendTranscript = document.getElementById("btn-send-transcript");
  const btnRetryVoice = document.getElementById("btn-retry-voice");

  const voiceControlsIdle = document.getElementById("voice-controls-idle");
  const voiceControlsListening = document.getElementById("voice-controls-listening");
  const btnVoiceToggle = document.getElementById("btn-voice-toggle");
  const voiceActionLabel = document.getElementById("voice-action-label");
  const btnStopListening = document.getElementById("btn-stop-listening");

  /* ── DOM — Phone Future Panel ────────────────────────────── */
  const btnPhoneUseWeb = document.getElementById("btn-phone-use-web");
  const btnPhoneUseChat = document.getElementById("btn-phone-use-chat");

  /* ── DOM — Card Footer ───────────────────────────────────── */
  const btnMute = document.getElementById("btn-mute");
  const muteLabel = document.getElementById("mute-label");
  const btnNewChat = document.getElementById("btn-new-chat");

  /* ── DOM — Voice Diagnostics & Telemetry ─────────────────── */
  const diagMic = document.getElementById("diag-mic");
  const diagSignal = document.getElementById("diag-signal");
  const diagWebRtc = document.getElementById("diag-webrtc");
  const diagServerAudio = document.getElementById("diag-server-audio");
  const diagVad = document.getElementById("diag-vad");
  const diagStt = document.getElementById("diag-stt");
  const diagAgent = document.getElementById("diag-agent");
  const diagAudioOut = document.getElementById("diag-audio-out");
  const diagSttProvider = document.getElementById("diag-stt-provider");
  const diagTtsProvider = document.getElementById("diag-tts-provider");

  const diagLatStt = document.getElementById("diag-lat-stt");
  const diagLatAgent = document.getElementById("diag-lat-agent");
  const diagLatTts = document.getElementById("diag-lat-tts");
  const diagLatTotal = document.getElementById("diag-lat-total");

  let realtimeSignalAnalyser = null;
  let realtimeSignalInterval = null;

  function setDiagnostic(key, text, className) {
    let el = null;
    if (key === "mic") el = diagMic;
    else if (key === "signal") el = diagSignal;
    else if (key === "webrtc") el = diagWebRtc;
    else if (key === "server_audio") el = diagServerAudio;
    else if (key === "vad") el = diagVad;
    else if (key === "stt") el = diagStt;
    else if (key === "agent") el = diagAgent;
    else if (key === "audio_out") el = diagAudioOut;
    else if (key === "stt_provider") el = diagSttProvider;
    else if (key === "tts_provider") el = diagTtsProvider;

    if (!el) return;
    el.textContent = text;
    el.className = "diag-val" + (className ? " " + className : "");
  }

  async function refreshVoiceProviderStatus() {
    try {
      const response = await fetch("/voice/providers/status");
      if (!response.ok) return;
      const data = await response.json();
      if (data.stt && data.stt.active) {
        setDiagnostic(
          "stt_provider",
          String(data.stt.active).toUpperCase() + (data.stt.degraded ? " (FALLBACK)" : ""),
          data.stt.degraded ? "diag-waiting" : "diag-ready"
        );
      }
      if (data.tts && data.tts.active) {
        setDiagnostic(
          "tts_provider",
          String(data.tts.active).toUpperCase() + (data.tts.degraded ? " (FALLBACK)" : ""),
          data.tts.degraded ? "diag-waiting" : "diag-ready"
        );
      }
    } catch (_) {
      // Non-critical diagnostic feature
    }
  }

  function setTurnLatency(metrics) {
    if (!metrics) return;
    const formatMs = function (val) {
      if (val === null || val === undefined || isNaN(val)) return "—";
      if (val >= 1000) return (val / 1000).toFixed(2) + " s";
      return Math.round(val) + " ms";
    };
    if (diagLatStt) diagLatStt.textContent = formatMs(metrics.speech_end_to_transcript_ms);
    if (diagLatAgent) diagLatAgent.textContent = formatMs(metrics.transcript_to_agent_response_ms);
    if (diagLatTts) diagLatTts.textContent = formatMs(metrics.agent_response_to_first_audio_ms);
    if (diagLatTotal) diagLatTotal.textContent = formatMs(metrics.speech_end_to_first_audio_ms);
  }

  function resetDiagnostics() {
    setDiagnostic("mic", "READY", "diag-ready");
    setDiagnostic("signal", "WAITING", "diag-waiting");
    setDiagnostic("webrtc", "IDLE", "diag-idle");
    setDiagnostic("server_audio", "WAITING", "diag-waiting");
    setDiagnostic("vad", "IDLE", "diag-idle");
    setDiagnostic("stt", "WAITING", "diag-waiting");
    setDiagnostic("agent", "WAITING", "diag-waiting");
    setDiagnostic("audio_out", "WAITING", "diag-waiting");
  }

  function startMicrophoneSignalMonitor(stream) {
    stopMicrophoneSignalMonitor();
    try {
      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      if (!AudioContextClass) return;
      realtimeSignalAnalyser = new AudioContextClass();
      const source = realtimeSignalAnalyser.createMediaStreamSource(stream);
      const analyser = realtimeSignalAnalyser.createAnalyser();
      analyser.fftSize = 256;
      source.connect(analyser);

      const buffer = new Uint8Array(analyser.frequencyBinCount);
      realtimeSignalInterval = setInterval(function () {
        if (!realtimeActive) {
          stopMicrophoneSignalMonitor();
          return;
        }
        analyser.getByteTimeDomainData(buffer);
        let sum = 0;
        for (let i = 0; i < buffer.length; i += 1) {
          const norm = (buffer[i] - 128) / 128;
          sum += norm * norm;
        }
        const rms = Math.sqrt(sum / buffer.length);
        if (rms > 0.012) {
          setDiagnostic("signal", "DETECTED", "diag-detected");
        } else {
          setDiagnostic("signal", "WAITING", "diag-waiting");
        }
      }, 200);
    } catch (_) {
      // Non-critical diagnostic feature
    }
  }

  function stopMicrophoneSignalMonitor() {
    if (realtimeSignalInterval) {
      clearInterval(realtimeSignalInterval);
      realtimeSignalInterval = null;
    }
    if (realtimeSignalAnalyser) {
      try { realtimeSignalAnalyser.close(); } catch (_) {}
      realtimeSignalAnalyser = null;
    }
  }

  /* ── Initial UI State ────────────────────────────────────── */
  if (loadingIndicator) {
    loadingIndicator.hidden = true;
    loadingIndicator.setAttribute("aria-hidden", "true");
  }
  if (bannerPermission) {
    bannerPermission.hidden = true;
  }

  /* ─────────────────────────────────────────────────────────
     HELPER FUNCTIONS — required by tests
  ───────────────────────────────────────────────────────── */

  function setLoading(isLoading) {
    if (loadingIndicator) {
      loadingIndicator.hidden = !isLoading;
      loadingIndicator.setAttribute("aria-hidden", String(!isLoading));
    }
    if (isLoading && currentMode === "voice") {
      setVoiceOrbState("thinking", "Checking that for you…", "Your receptionist is reviewing availability.");
    }
  }

  function showUnsupportedWarning() {
    if (bannerUnsupported) bannerUnsupported.hidden = false;
    if (bannerPermission) bannerPermission.hidden = true;
  }

  function showMicrophonePermissionWarning() {
    if (bannerUnsupported) bannerUnsupported.hidden = true;
    if (bannerPermission) bannerPermission.hidden = false;
  }

  function clearMicrophonePermissionWarning() {
    if (bannerPermission) bannerPermission.hidden = true;
  }

  function setSpeechRecognitionAvailable(isAvailable) {
    if (isAvailable) {
      if (bannerUnsupported) bannerUnsupported.hidden = true;
    } else {
      showUnsupportedWarning();
    }
  }

  function resetRequestState() {
    isSending = false;
    if (btnSend) btnSend.disabled = false;
    if (messageInput) messageInput.disabled = false;
    setLoading(false);
    focusMessageInputIfChatReady();
  }

  function clearVoiceTimers() {
    if (voiceRestartTimer) {
      clearTimeout(voiceRestartTimer);
      voiceRestartTimer = null;
    }
    if (voiceListeningTimeout) {
      clearTimeout(voiceListeningTimeout);
      voiceListeningTimeout = null;
    }
  }

  function resetVoiceTranscriptBuffers() {
    voiceFinalTranscriptBuffer = "";
    if (voiceInterim) voiceInterim.textContent = "";
    updateVoiceTranscriptReview("");
    setTranscriptActionAvailability(false);
  }

  function stopRecognitionFor(reason) {
    manualListening = false;
    clearVoiceTimers();
    if (recognition && isListening) {
      try { recognition.stop(); } catch (_) {}
    }
    if (reason === "send" || reason === "new-conversation") {
      resetVoiceTranscriptBuffers();
      // Only hide transcript box on new-conversation; on send we stay in chat view anyway
      if (reason === "new-conversation") {
        hideVoiceTranscriptReview();
      }
    }
  }

  function armVoiceListeningTimeout() {
    if (voiceListeningTimeout) clearTimeout(voiceListeningTimeout);
    voiceListeningTimeout = setTimeout(function () {
      manualListening = false;
      if (recognition && isListening) {
        try { recognition.stop(); } catch (_) {}
      }
      setStatus("ready", "Ready");
      setVoiceOrbState("ready", "Transcript ready", "Review below and click Send when ready.");
      if (voiceFinalTranscriptBuffer.trim()) {
        setTranscriptActionAvailability(true);
        showVoiceControls("transcript");
      } else {
        updateVoiceTranscriptReview("No speech was captured. Click Start Speaking to try again.");
        setTranscriptActionAvailability(false);
        showVoiceControls("transcript");
      }
    }, VOICE_LISTENING_TIMEOUT_MS);
  }

  function scrollTranscriptToLatest() {
    const scrollTarget = chatScrollContainer || chatTranscript;
    if (!scrollTarget) return;
    window.requestAnimationFrame(function () {
      scrollTarget.scrollTop = scrollTarget.scrollHeight;
      window.requestAnimationFrame(function () {
        scrollTarget.scrollTop = scrollTarget.scrollHeight;
      });
      window.setTimeout(function () {
        scrollTarget.scrollTop = scrollTarget.scrollHeight;
      }, 0);
    });
  }

  function updateVoiceTranscriptReview(text) {
    if (!voiceTranscriptText) return;
    if ("value" in voiceTranscriptText) {
      voiceTranscriptText.value = text;
    }
    voiceTranscriptText.textContent = text;
  }

  function showVoiceTranscriptReview() {
    if (voiceTranscriptBox) {
      voiceTranscriptBox.hidden = false;
    }
  }

  function hideVoiceTranscriptReview() {
    if (voiceTranscriptBox) {
      voiceTranscriptBox.hidden = true;
    }
  }

  function resetVoiceReviewForListening() {
    showVoiceTranscriptReview();
    updateVoiceTranscriptReview("Listening… your words will appear here for review before sending.");
  }

  function setTranscriptActionAvailability(canSend) {
    if (btnSendTranscript) {
      btnSendTranscript.disabled = !canSend;
    }
    if (btnRetryVoice) {
      btnRetryVoice.disabled = false;
    }
  }

  function focusMessageInputIfChatReady() {
    if (
      currentMode !== "chat" ||
      isListening ||
      manualListening ||
      currentVoiceChannel === "phone" ||
      !messageInput ||
      messageInput.disabled
    ) {
      return;
    }
    window.requestAnimationFrame(function () {
      if (
        currentMode === "chat" &&
        !isListening &&
        !manualListening &&
        currentVoiceChannel !== "phone" &&
        messageInput &&
        !messageInput.disabled
      ) {
        messageInput.focus();
      }
    });
  }

  /* ─────────────────────────────────────────────────────────
     STATUS
  ───────────────────────────────────────────────────────── */

  function setStatus(state, text) {
    if (statusIndicator) {
      statusIndicator.className = "status-pill status-" + state;
    }
    if (statusText) {
      statusText.textContent = text;
    }
  }

  /* ─────────────────────────────────────────────────────────
     VOICE ORB STATE
  ───────────────────────────────────────────────────────── */

  function setVoiceOrbState(stateClass, title, subtitle) {
    if (!voiceOrb) return;
    voiceOrb.className = "voice-orb state-" + stateClass;
    if (voiceStateTitle) voiceStateTitle.textContent = title;
    if (voiceStateSub) voiceStateSub.textContent = subtitle;
  }

  /* ─────────────────────────────────────────────────────────
     VOICE PROGRESSIVE DISCLOSURE
  ───────────────────────────────────────────────────────── */

  function showVoiceControls(which) {
    // which: "idle" | "listening" | "transcript"
    // Compliance panels (hidden via CSS visually; kept for test contract)
    if (voiceControlsIdle) voiceControlsIdle.hidden = (which !== "idle");
    if (voiceControlsListening) voiceControlsListening.hidden = (which !== "listening");
    // Transcript bar is ALWAYS visible in web voice — never hidden by showVoiceControls
    // Only new-conversation hides it (via hideVoiceTranscriptReview called from stopRecognitionFor)
    if (which === "listening" || which === "transcript") {
      showVoiceTranscriptReview();
    }
    // Update Web Call button visual state to reflect active/stop vs start
    if (btnVoiceChannelWeb) {
      const isActive = (which === "listening");
      btnVoiceChannelWeb.classList.toggle("listening", isActive);
      btnVoiceChannelWeb.setAttribute("aria-label",
        isActive ? "Stop listening" : "Start Web Voice session");
    }
  }

  /* ─────────────────────────────────────────────────────────
     MODE SWITCHER
  ───────────────────────────────────────────────────────── */

  function switchMode(mode) {
    currentMode = mode;
    if (mode === "chat") {
      tabChat.classList.add("active");
      tabChat.setAttribute("aria-selected", "true");
      tabVoice.classList.remove("active");
      tabVoice.setAttribute("aria-selected", "false");
      viewChat.hidden = false;
      viewChat.classList.add("active-view");
      viewVoice.hidden = true;
      viewVoice.classList.remove("active-view");
      scrollTranscriptToLatest();
    } else {
      tabVoice.classList.add("active");
      tabVoice.setAttribute("aria-selected", "true");
      tabChat.classList.remove("active");
      tabChat.setAttribute("aria-selected", "false");
      viewVoice.hidden = false;
      viewVoice.classList.add("active-view");
      viewChat.hidden = true;
      viewChat.classList.remove("active-view");
      // Restore voice channel sub-state
      showVoiceChannel(currentVoiceChannel);
    }
  }

  /* ─────────────────────────────────────────────────────────
     VOICE CHANNEL SUB-SELECTOR
  ───────────────────────────────────────────────────────── */

  function showVoiceChannel(channel) {
    currentVoiceChannel = channel;
    const isWeb = (channel === "web");

    if (btnVoiceChannelWeb) {
      btnVoiceChannelWeb.classList.toggle("active", isWeb);
      btnVoiceChannelWeb.setAttribute("aria-pressed", String(isWeb));
    }
    if (btnVoiceChannelPhone) {
      btnVoiceChannelPhone.classList.toggle("active", !isWeb);
      btnVoiceChannelPhone.setAttribute("aria-pressed", String(!isWeb));
    }
    if (panelWebVoice) panelWebVoice.hidden = !isWeb;
    if (panelPhoneCall) panelPhoneCall.hidden = isWeb;

    if (isWeb) {
      // Show transcript bar immediately so it's always visible in Web Voice
      showVoiceTranscriptReview();
      if (!isListening) {
        setVoiceOrbState("idle", "Ready when you are", "Click Web call to talk with the receptionist.");
        showVoiceControls("idle");
      }
    } else {
      // Phone channel — hide transcript bar
      hideVoiceTranscriptReview();
    }
  }

  /* ─────────────────────────────────────────────────────────
     MARKDOWN STRIP (for TTS only — never for display)
  ───────────────────────────────────────────────────────── */

  function stripMarkdown(text) {
    if (!text) return "";
    return text
      .replace(/\*\*(.*?)\*\*/g, "$1")
      .replace(/\*(.*?)\*/g, "$1")
      .replace(/`(.*?)`/g, "$1")
      .replace(/^#+\s+/gm, "")
      .replace(/^[-*+]\s+/gm, "")
      .trim();
  }

  /* ─────────────────────────────────────────────────────────
     TRANSCRIPT PERSISTENCE & ISOLATION HELPERS
  ───────────────────────────────────────────────────────── */

  function saveTranscriptToStorage() {
    if (!chatTranscript) return;
    const items = [];
    const bubbles = chatTranscript.querySelectorAll(".message-bubble");
    bubbles.forEach(function (bubble) {
      const senderEl = bubble.querySelector(".message-sender");
      const textEl = bubble.querySelector(".message-text");
      if (senderEl && textEl) {
        items.push({
          sender: senderEl.textContent,
          text: textEl.textContent,
        });
      }
    });
    try {
      if (items.length > 0) {
        sessionStorage.setItem(STORAGE_KEY_TRANSCRIPT, JSON.stringify(items));
      } else {
        sessionStorage.removeItem(STORAGE_KEY_TRANSCRIPT);
      }
    } catch (_) {}
  }

  function loadTranscriptFromStorage() {
    try {
      const raw = sessionStorage.getItem(STORAGE_KEY_TRANSCRIPT);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed) && parsed.length > 0) {
        return parsed;
      }
    } catch (_) {}
    return null;
  }

  /* ─────────────────────────────────────────────────────────
     APPEND MESSAGE — textContent only for XSS safety
  ───────────────────────────────────────────────────────── */

  function appendMessage(sender, text, shouldSave) {
    if (!chatTranscript) return;

    const bubble = document.createElement("div");
    const isUser = sender === "You";
    bubble.className = "message-bubble " + (isUser ? "user-bubble" : "assistant-bubble");

    const senderDiv = document.createElement("div");
    senderDiv.className = "message-sender";
    senderDiv.textContent = sender;

    const textDiv = document.createElement("div");
    textDiv.className = "message-text";
    textDiv.textContent = text;

    bubble.appendChild(senderDiv);
    bubble.appendChild(textDiv);
    chatTranscript.appendChild(bubble);

    // Hide suggestion chips once real interaction begins (more than 1 message or user message)
    if (quickStartChips) {
      if (chatTranscript.children.length > 1 || isUser) {
        quickStartChips.style.display = "none";
      }
    }

    if (shouldSave !== false) {
      saveTranscriptToStorage();
    }

    scrollTranscriptToLatest();
  }

  /* ─────────────────────────────────────────────────────────
     SPEECH SYNTHESIS (TTS)
  ───────────────────────────────────────────────────────── */

  function speakResponse(text) {
    if (isMuted || !("speechSynthesis" in window)) return;
    try {
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(stripMarkdown(text));
      utterance.rate = 1.0;
      utterance.pitch = 1.0;
      utterance.lang = "en-US";

      utterance.onstart = function () {
        isAssistantSpeaking = true;
        if (currentMode === "voice") {
          setVoiceOrbState("speaking", "Speaking…", "Your receptionist is reading the response.");
        }
      };

      utterance.onend = function () {
        isAssistantSpeaking = false;
        if (currentMode === "voice") {
          setVoiceOrbState("idle", "Ready when you are", "Click Web call to talk with the receptionist.");
          // Do not call showVoiceControls("idle") — that would hide the transcript bar
          if (voiceControlsIdle) voiceControlsIdle.hidden = false;
          if (voiceControlsListening) voiceControlsListening.hidden = true;
          if (btnVoiceChannelWeb) {
            btnVoiceChannelWeb.classList.remove("listening");
            btnVoiceChannelWeb.setAttribute("aria-label", "Start Web Voice session");
          }
        }
      };

      utterance.onerror = function () {
        isAssistantSpeaking = false;
        if (currentMode === "voice") {
          setVoiceOrbState("idle", "Ready when you are", "Click Web call to talk with the receptionist.");
          if (voiceControlsIdle) voiceControlsIdle.hidden = false;
          if (voiceControlsListening) voiceControlsListening.hidden = true;
          if (btnVoiceChannelWeb) {
            btnVoiceChannelWeb.classList.remove("listening");
            btnVoiceChannelWeb.setAttribute("aria-label", "Start Web Voice session");
          }
        }
      };

      window.speechSynthesis.speak(utterance);
    } catch (err) {
      console.warn("Speech synthesis error:", err);
    }
  }

  /* ─────────────────────────────────────────────────────────
     SPEECH RECOGNITION
  ───────────────────────────────────────────────────────── */

  function realtimeWsUrl() {
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    return protocol + "//" + window.location.host + REALTIME_VOICE_ENDPOINT;
  }

  function preferWebSocketDebugTransport() {
    const params = new URLSearchParams(window.location.search);
    return params.get("voiceTransport") === "websocket";
  }

  function attachRealtimeDataChannel(channel) {
    realtimeDataChannel = channel;
    realtimeDataChannel.onopen = function () {
      if (realtimeTransport === "webrtc") {
        isListening = true;
        manualListening = true;
        setDiagnostic("webrtc", "CONNECTED", "diag-connected");
        setVoiceOrbState("listening", "Listening\u2026", "Web Call connected. Speak naturally.");
        showVoiceControls("listening");
      }
    };
    realtimeDataChannel.onmessage = function (message) {
      try { handleRealtimeVoiceEvent(JSON.parse(message.data)); } catch (err) {
        console.warn("Realtime voice event error:", err);
      }
    };
    realtimeDataChannel.onclose = function () {
      if (realtimeTransport === "webrtc") {
        setDiagnostic("webrtc", "DISCONNECTED", "diag-idle");
        setVoiceOrbState("idle", "Disconnected", "Click Web call to reconnect.");
      }
    };
    realtimeDataChannel.onerror = function () {
      setDiagnostic("webrtc", "ERROR", "diag-error");
    };
  }

  async function startRealtimeWebRtcCall() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || !window.RTCPeerConnection) {
      setDiagnostic("mic", "UNSUPPORTED", "diag-error");
      return false;
    }
    if (realtimeStartInProgress || realtimeActive) return true;
    if (realtimePeerConnection || realtimeSocket) {
      stopRealtimeWebCall();
    }
    realtimeStartInProgress = true;
    clearMicrophonePermissionWarning();
    stopRealtimePlaybackForGeneration();
    realtimeActive = true;
    realtimeTransport = "webrtc";
    setDiagnostic("webrtc", "CONNECTING", "diag-connecting");
    setDiagnostic("mic", "PROMPT", "diag-waiting");
    setVoiceOrbState("connecting", "Connecting\u2026", "Requesting microphone permission.");
    showVoiceControls("listening");

    try {
      realtimeMediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
    } catch (err) {
      realtimeStartInProgress = false;
      realtimeActive = false;
      if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
        setDiagnostic("mic", "BLOCKED", "diag-blocked");
        showMicrophonePermissionWarning();
      } else {
        setDiagnostic("mic", "UNAVAILABLE", "diag-error");
      }
      setVoiceOrbState("idle", "Microphone unavailable", "Please grant microphone access or use Chat.");
      showVoiceControls("idle");
      throw err;
    }

    const microphoneTracks = realtimeMediaStream.getAudioTracks();
    if (!microphoneTracks.length) {
      realtimeStartInProgress = false;
      realtimeActive = false;
      setDiagnostic("mic", "NO TRACK", "diag-error");
      throw new Error("No microphone audio track was provided by the browser.");
    }
    setDiagnostic("mic", "LIVE", "diag-ready");
    startMicrophoneSignalMonitor(realtimeMediaStream);

    realtimePeerConnection = new RTCPeerConnection();
    // A browser SDP offer only includes the SCTP/application m-line when the
    // offering side has created at least one data channel first. Without
    // this, the server's own createDataChannel("voice-events") has nothing
    // to negotiate into the answer, ondatachannel never fires on the
    // browser, and every realtime event (transcripts, telemetry, barge-in
    // notifications) silently never arrives. This bootstrap channel is not
    // used directly; the server-opened "voice-events" channel received via
    // ondatachannel below is what the app actually talks over.
    realtimePeerConnection.createDataChannel("voice-events-bootstrap");
    realtimePeerConnection.ondatachannel = function (event) {
      attachRealtimeDataChannel(event.channel);
    };
    realtimePeerConnection.ontrack = function (event) {
      if (!realtimeRemoteAudio) {
        realtimeRemoteAudio = document.createElement("audio");
        realtimeRemoteAudio.autoplay = true;
      }
      if (event.streams && event.streams[0]) {
        realtimeRemoteAudio.srcObject = event.streams[0];
      }
    };
    realtimePeerConnection.onconnectionstatechange = function () {
      if (!realtimePeerConnection) return;
      if (realtimePeerConnection.connectionState === "connected") {
        isListening = true;
        manualListening = true;
        setDiagnostic("webrtc", "CONNECTED", "diag-connected");
        setVoiceOrbState("listening", "Listening\u2026", "Web Call connected. Speak naturally.");
        showVoiceControls("listening");
      } else if (realtimePeerConnection.connectionState === "connecting") {
        setDiagnostic("webrtc", "CONNECTING", "diag-connecting");
        setVoiceOrbState("connecting", "Connecting\u2026", "Establishing the Web Call media path.");
      } else if (["failed", "closed", "disconnected"].includes(realtimePeerConnection.connectionState)) {
        realtimeActive = false;
        setDiagnostic("webrtc", realtimePeerConnection.connectionState.toUpperCase(), "diag-idle");
        setVoiceOrbState("idle", "Disconnected", "Click Web call to reconnect.");
      }
    };
    realtimePeerConnection.oniceconnectionstatechange = function () {
      if (!realtimePeerConnection) return;
      if (realtimePeerConnection.iceConnectionState === "connected" || realtimePeerConnection.iceConnectionState === "completed") {
        setVoiceOrbState("listening", "Listening\u2026", "Microphone media path is connected.");
      } else if (realtimePeerConnection.iceConnectionState === "failed") {
        setDiagnostic("webrtc", "ICE FAILED", "diag-error");
        setVoiceOrbState("error", "Voice connection failed", "The browser could not establish the Web Call media path.");
      }
    };
    microphoneTracks.forEach(function (track) {
      if (track.readyState !== "live") {
        realtimeStartInProgress = false;
        setDiagnostic("mic", "NOT LIVE", "diag-error");
        throw new Error("Microphone audio track is not live.");
      }
      track.onended = function () {
        setDiagnostic("mic", "ENDED", "diag-error");
        stopRealtimeWebCall();
      };
      realtimePeerConnection.addTrack(track, realtimeMediaStream);
    });

    const offer = await realtimePeerConnection.createOffer();
    await realtimePeerConnection.setLocalDescription(offer);
    const response = await fetch(WEBRTC_VOICE_OFFER_ENDPOINT, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        type: realtimePeerConnection.localDescription.type,
        sdp: realtimePeerConnection.localDescription.sdp,
        thread_id: currentThreadId || null,
      }),
    });
    if (!response.ok) {
      setDiagnostic("webrtc", "OFFER FAILED", "diag-error");
      throw new Error("WebRTC signaling failed with HTTP " + response.status);
    }
    const answer = await response.json();
    realtimeVoiceSessionId = answer.voice_session_id || null;
    realtimeTransportConnectionId = answer.transport_connection_id || null;
    if (answer.thread_id) {
      currentThreadId = answer.thread_id;
      sessionStorage.setItem(STORAGE_KEY_THREAD, answer.thread_id);
    }
    await realtimePeerConnection.setRemoteDescription({
      type: answer.type,
      sdp: answer.sdp,
    });
    isListening = true;
    manualListening = true;
    realtimeStartInProgress = false;
    setVoiceOrbState("connecting", "Connecting\u2026", "Waiting for Web Call media and event channels.");
    showVoiceControls("listening");
    return true;
  }

  function invalidateRealtimeGeneration(generationId) {
    if (generationId == null) return;
    cancelledAudioGenerationIds[generationId] = true;
    if (currentAudioGenerationId === generationId) {
      currentAudioGenerationId = null;
    }
    stopRealtimePlaybackForGeneration(generationId);
    if (realtimeRemoteAudio) {
      realtimeRemoteAudio.muted = true;
    }
  }

  function unmuteRealtimeRemoteAudioForGeneration(generationId) {
    if (generationId == null || cancelledAudioGenerationIds[generationId]) return;
    if (realtimeRemoteAudio) {
      realtimeRemoteAudio.muted = false;
    }
  }

  function stopRealtimePlaybackForGeneration(generationId) {
    queuedAudioSources.forEach(function (entry) {
      if (!generationId || entry.generationId === generationId) {
        try { entry.source.stop(); } catch (_) {}
      }
    });
    queuedAudioSources = queuedAudioSources.filter(function (entry) {
      return generationId && entry.generationId !== generationId;
    });
  }

  function decodePcm16Base64ToFloat32(audioBase64) {
    const binary = window.atob(audioBase64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) {
      bytes[i] = binary.charCodeAt(i);
    }
    const samples = new Int16Array(bytes.buffer);
    const floats = new Float32Array(samples.length);
    for (let i = 0; i < samples.length; i += 1) {
      floats[i] = Math.max(-1, Math.min(1, samples[i] / 32768));
    }
    return floats;
  }

  function playRealtimeAudioDelta(event) {
    if (isMuted || !event.audio) return;
    if (event.generation_id == null) return;
    if (cancelledAudioGenerationIds[event.generation_id]) return;
    if (event.generation_id !== currentAudioGenerationId) return;
    if (!realtimeAudioContext) {
      realtimeAudioContext = new (window.AudioContext || window.webkitAudioContext)();
    }
    const sampleRate = event.sample_rate || REALTIME_SAMPLE_RATE;
    const floats = decodePcm16Base64ToFloat32(event.audio);
    const buffer = realtimeAudioContext.createBuffer(1, floats.length, sampleRate);
    buffer.copyToChannel(floats, 0);
    const source = realtimeAudioContext.createBufferSource();
    source.buffer = buffer;
    source.connect(realtimeAudioContext.destination);
    queuedAudioSources.push({ generationId: event.generation_id, source: source });
    setDiagnostic("audio_out", "PLAYING", "diag-playing");
    source.onended = function () {
      queuedAudioSources = queuedAudioSources.filter(function (entry) {
        return entry.source !== source;
      });
      if (!queuedAudioSources.length) {
        setDiagnostic("audio_out", "READY", "diag-ready");
      }
    };
    source.start();
  }

  function downsampleTo16k(input, inputSampleRate) {
    if (inputSampleRate === REALTIME_SAMPLE_RATE) return input;
    const ratio = inputSampleRate / REALTIME_SAMPLE_RATE;
    const outputLength = Math.floor(input.length / ratio);
    const output = new Float32Array(outputLength);
    for (let i = 0; i < outputLength; i += 1) {
      output[i] = input[Math.floor(i * ratio)];
    }
    return output;
  }

  function float32ToPcm16Bytes(samples) {
    const bytes = new ArrayBuffer(samples.length * 2);
    const view = new DataView(bytes);
    for (let i = 0; i < samples.length; i += 1) {
      const sample = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(i * 2, sample < 0 ? sample * 32768 : sample * 32767, true);
    }
    return bytes;
  }

  function sendRealtimeAudio(inputSamples, inputSampleRate) {
    if (!realtimeSocket || realtimeSocket.readyState !== WebSocket.OPEN) return;
    if (!realtimeVoiceSessionId || !realtimeActive) return;
    const mono16k = downsampleTo16k(inputSamples, inputSampleRate);
    const pcm16 = float32ToPcm16Bytes(mono16k);
    realtimeSequence += 1;
    realtimeSocket.send(pcm16);
  }

  function handleRealtimeVoiceEvent(event) {
    if (event.type === "session.created") {
      realtimeVoiceSessionId = event.voice_session_id;
      if (event.thread_id) {
        currentThreadId = event.thread_id;
        sessionStorage.setItem(STORAGE_KEY_THREAD, event.thread_id);
      }
      setDiagnostic("vad", "IDLE", "diag-idle");
      setVoiceOrbState("listening", "Listening…", "Speak naturally. Server VAD is listening.");
      showVoiceControls("listening");
      refreshVoiceProviderStatus();
    } else if (event.type === "session.updated") {
      if (event.status === "prepared") {
        refreshVoiceProviderStatus();
        setVoiceOrbState("listening", "Listening\u2026", "Speech stack is ready. Speak naturally.");
      } else if (event.status === "audio_track_received") {
        setDiagnostic("server_audio", "TRACK RECEIVED", "diag-ready");
        setVoiceOrbState("listening", "Microphone connected", "Server received the browser audio track.");
      } else if (event.status === "first_audio_frame_received") {
        setDiagnostic("server_audio", "RECEIVING", "diag-ready");
        setVoiceOrbState("listening", "Listening\u2026", "Server is receiving live microphone audio.");
      } else if (event.status === "audio_frames_received") {
        setDiagnostic("server_audio", String(event.audio_frames_received || "") + " FRAMES", "diag-ready");
        setVoiceOrbState("listening", "Listening\u2026", "Server audio frame count: " + String(event.audio_frames_received || ""));
      } else if (event.status === "normalized_audio_signal") {
        setDiagnostic("server_audio", "SIGNAL OK", "diag-ready");
      } else if (event.status === "audio_track_ended") {
        setDiagnostic("server_audio", "ENDED", "diag-idle");
        setVoiceOrbState("idle", "Microphone stopped", "Click Web call to reconnect.");
      }
    } else if (event.type === "speech_started") {
      invalidateRealtimeGeneration(currentAudioGenerationId);
      setDiagnostic("vad", "DETECTED", "diag-detected");
      setDiagnostic("stt", "WAITING", "diag-waiting");
      setVoiceOrbState("listening", "Listening…", "I hear you. Keep speaking.");
    } else if (event.type === "speech_stopped") {
      setDiagnostic("vad", "IDLE", "diag-idle");
      setDiagnostic("stt", "TRANSCRIBING", "diag-transcribing");
      setVoiceOrbState("transcribing", "Transcribing…", "Converting your speech to text.");
    } else if (event.type === "transcript.partial") {
      const partialText = event.text || "";
      if (voiceInterim) {
        voiceInterim.textContent = partialText ? "\u201C" + partialText + "\u2026\u201D" : "";
      }
    } else if (event.type === "transcript.final") {
      const text = event.text || "";
      voiceFinalTranscriptBuffer = text;
      if (messageInput) messageInput.value = text;
      updateVoiceTranscriptReview(text);
      appendMessage("You", text);
      if (voiceInterim) voiceInterim.textContent = "";
      setDiagnostic("stt", "READY", "diag-ready");
      setDiagnostic("agent", "THINKING", "diag-thinking");
      setVoiceOrbState("thinking", "Thinking…", "Your receptionist is checking the appointment system.");
    } else if (event.type === "response.created") {
      currentAudioGenerationId = event.generation_id;
      unmuteRealtimeRemoteAudioForGeneration(event.generation_id);
      setDiagnostic("agent", "THINKING", "diag-thinking");
      setVoiceOrbState("thinking", "Thinking…", "Preparing a response.");
    } else if (event.type === "response.text.done") {
      if (event.thread_id) {
        currentThreadId = event.thread_id;
        sessionStorage.setItem(STORAGE_KEY_THREAD, event.thread_id);
      }
      appendMessage("Receptionist", event.text || "");
      setDiagnostic("agent", "RESPONDED", "diag-responded");
      setDiagnostic("audio_out", "PREPARING", "diag-waiting");
      setVoiceOrbState("speaking", "Speaking…", "Playing server-generated assistant audio.");
    } else if (event.type === "response.audio.delta") {
      playRealtimeAudioDelta(event);
    } else if (event.type === "response.audio.done") {
      if (event.generation_id != null && cancelledAudioGenerationIds[event.generation_id]) return;
      if (event.generation_id != null && event.generation_id !== currentAudioGenerationId) return;
      if (event.generation_id === currentAudioGenerationId) {
        currentAudioGenerationId = null;
      }
      setDiagnostic("audio_out", "READY", "diag-ready");
      if (event.payload && event.payload.latency) {
        setTurnLatency(event.payload.latency);
      } else if (event.latency) {
        setTurnLatency(event.latency);
      }
      setVoiceOrbState("idle", "Ready when you are", "Click Web call to talk again.");
    } else if (event.type === "telemetry") {
      setTurnLatency(event.payload || event);
    } else if (event.type === "barge_in.detected") {
      invalidateRealtimeGeneration(event.generation_id);
      setDiagnostic("vad", "BARGE_IN_DETECTED", "diag-detected");
      setDiagnostic("audio_out", "INTERRUPTED", "diag-waiting");
      setVoiceOrbState("interrupted", "Interrupted", "Listening for your new request.");
    } else if (event.type === "response.cancelled") {
      invalidateRealtimeGeneration(event.generation_id);
      setDiagnostic("vad", "INTERRUPTED", "diag-waiting");
      setDiagnostic("audio_out", "INTERRUPTED", "diag-waiting");
      setVoiceOrbState("interrupted", "Interrupted", "Listening for your new request.");
    } else if (event.type === "session.error") {
      appendMessage("Notice", event.error || (event.payload && event.payload.message) || "Realtime voice error.");
      setDiagnostic("stt", "RECOVERED", "diag-idle");
      setDiagnostic("audio_out", "RECOVERED", "diag-idle");
      setVoiceOrbState("error", "Voice error", event.error || "Please try again.");
    } else if (event.type === "session.ended") {
      setVoiceOrbState("idle", "Ready when you are", "Click Web call to start.");
    }
  }

  async function startRealtimeWebSocketCall() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || !window.WebSocket) {
      setDiagnostic("mic", "UNSUPPORTED", "diag-error");
      return false;
    }
    if (realtimeStartInProgress || realtimeActive) return true;
    realtimeStartInProgress = true;
    clearMicrophonePermissionWarning();
    stopRealtimePlaybackForGeneration();
    realtimeActive = true;
    realtimeTransport = "websocket";
    realtimeSequence = 0;
    setDiagnostic("webrtc", "WS CONNECTING", "diag-connecting");
    realtimeSocket = new WebSocket(realtimeWsUrl());
    realtimeSocket.binaryType = "arraybuffer";
    realtimeSocket.onmessage = function (message) {
      try { handleRealtimeVoiceEvent(JSON.parse(message.data)); } catch (err) {
        console.warn("Realtime voice event error:", err);
      }
    };
    realtimeSocket.onerror = function () {
      setDiagnostic("webrtc", "WS ERROR", "diag-error");
      setVoiceOrbState("error", "Disconnected", "Realtime Web Call connection failed.");
    };
    realtimeSocket.onclose = function () {
      realtimeActive = false;
      setDiagnostic("webrtc", "WS CLOSED", "diag-idle");
      showVoiceControls("idle");
      setVoiceOrbState("idle", "Disconnected", "Click Web call to reconnect.");
    };
    await new Promise(function (resolve, reject) {
      realtimeSocket.onopen = resolve;
      realtimeSocket.onerror = reject;
    });
    setDiagnostic("webrtc", "WS CONNECTED", "diag-connected");
    realtimeSocket.send(JSON.stringify({
      type: "session.create",
      thread_id: currentThreadId || null,
    }));
    realtimeMediaStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    setDiagnostic("mic", "LIVE", "diag-ready");
    startMicrophoneSignalMonitor(realtimeMediaStream);

    realtimeAudioContext = new (window.AudioContext || window.webkitAudioContext)();
    if (realtimeAudioContext.audioWorklet) {
      // AudioWorklet is the preferred production path; this prototype
      // uses ScriptProcessor fallback to avoid adding another UI/file surface.
    }
    realtimeSource = realtimeAudioContext.createMediaStreamSource(realtimeMediaStream);
    realtimeProcessor = realtimeAudioContext.createScriptProcessor(4096, 1, 1);
    realtimeProcessor.onaudioprocess = function (event) {
      const input = event.inputBuffer.getChannelData(0);
      sendRealtimeAudio(input, realtimeAudioContext.sampleRate);
    };
    realtimeSource.connect(realtimeProcessor);
    realtimeProcessor.connect(realtimeAudioContext.destination);
    isListening = true;
    manualListening = true;
    realtimeStartInProgress = false;
    setVoiceOrbState("connecting", "Connecting…", "Starting realtime Web Call.");
    showVoiceControls("listening");
    return true;
  }

  async function startRealtimeWebCall() {
    if (realtimeActive || realtimeStartInProgress) {
      return true;
    }
    if (!preferWebSocketDebugTransport()) {
      try {
        if (await startRealtimeWebRtcCall()) return true;
      } catch (err) {
        console.warn("WebRTC Web Call unavailable, falling back to WebSocket realtime:", err);
        stopRealtimeWebCall();
      }
    }
    return startRealtimeWebSocketCall();
  }

  function stopRealtimeWebCall() {
    realtimeStartInProgress = false;
    realtimeActive = false;
    realtimeTransport = null;
    isListening = false;
    manualListening = false;
    stopMicrophoneSignalMonitor();
    stopRealtimePlaybackForGeneration();
    if (realtimeDataChannel && realtimeDataChannel.readyState === "open") {
      realtimeDataChannel.send(JSON.stringify({
        type: "session.close",
        voice_session_id: realtimeVoiceSessionId,
      }));
    }
    realtimeDataChannel = null;
    if (realtimePeerConnection) {
      try { realtimePeerConnection.close(); } catch (_) {}
      realtimePeerConnection = null;
    }
    if (realtimeRemoteAudio) {
      try { realtimeRemoteAudio.pause(); } catch (_) {}
      realtimeRemoteAudio.srcObject = null;
      realtimeRemoteAudio = null;
    }
    if (realtimeProcessor) {
      try { realtimeProcessor.disconnect(); } catch (_) {}
      realtimeProcessor = null;
    }
    if (realtimeSource) {
      try { realtimeSource.disconnect(); } catch (_) {}
      realtimeSource = null;
    }
    if (realtimeMediaStream) {
      realtimeMediaStream.getTracks().forEach(function (track) { track.stop(); });
      realtimeMediaStream = null;
    }
    if (realtimeSocket && realtimeSocket.readyState === WebSocket.OPEN) {
      realtimeSocket.send(JSON.stringify({
        type: "session.close",
        voice_session_id: realtimeVoiceSessionId,
      }));
      realtimeSocket.close();
    }
    realtimeSocket = null;
    realtimeVoiceSessionId = null;
    realtimeTransportConnectionId = null;
    currentAudioGenerationId = null;
    cancelledAudioGenerationIds = Object.create(null);
    resetDiagnostics();
    showVoiceControls("idle");
  }

  function cancelAssistantSpeechForBargeIn() {
    if ("speechSynthesis" in window) {
      try { window.speechSynthesis.cancel(); } catch (_) {}
    }
    if (isAssistantSpeaking) {
      isAssistantSpeaking = false;
      setVoiceOrbState("idle", "Ready when you are", "Starting microphone input.");
      // Do NOT call showVoiceControls("idle") here — it would hide the transcript bar
    }
  }

  function initSpeechRecognition() {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;

    if (!SpeechRecognition) {
      setSpeechRecognitionAvailable(false);
      if (btnStartSpeaking) btnStartSpeaking.disabled = true;
      if (btnVoiceToggle) btnVoiceToggle.disabled = true;
      if (btnStopListening) btnStopListening.disabled = true;
      return null;
    }

    setSpeechRecognitionAvailable(true);

    const instance = new SpeechRecognition();
    instance.continuous = true;
    instance.interimResults = true;
    instance.lang = "en-US";

    instance.onstart = function () {
      isListening = true;
      clearMicrophonePermissionWarning();
      armVoiceListeningTimeout();
      if (btnStartSpeaking) btnStartSpeaking.disabled = true;
      if (voiceInterim) voiceInterim.textContent = "";
      resetVoiceReviewForListening();
      setTranscriptActionAvailability(false);
      setStatus("listening", "Listening…");
      setVoiceOrbState("listening", "Listening…", "Speak clearly. Your words will appear below.");
      showVoiceControls("listening");
    };

    instance.onresult = function (event) {
      let interim = "";
      let finalTranscript = "";

      for (let i = event.resultIndex; i < event.results.length; ++i) {
        const t = event.results[i][0].transcript;
        if (event.results[i].isFinal) {
          finalTranscript += t;
        } else {
          interim += t;
        }
      }

      if (interim && voiceInterim) {
        voiceInterim.textContent = "\u201C" + interim + "\u2026\u201D";
        if (!voiceFinalTranscriptBuffer.trim()) {
          updateVoiceTranscriptReview("\u201C" + interim + "\u2026\u201D");
        }
      }

      if (finalTranscript) {
        // Strict: populate input only, NEVER auto-send
        voiceFinalTranscriptBuffer = (
          voiceFinalTranscriptBuffer + " " + finalTranscript
        ).trim();
        if (messageInput) messageInput.value = voiceFinalTranscriptBuffer;
        if (voiceInterim) voiceInterim.textContent = "";

        if (voiceTranscriptText) {
          voiceTranscriptText.value = voiceFinalTranscriptBuffer;
          voiceTranscriptText.textContent = voiceFinalTranscriptBuffer;
        }
        updateVoiceTranscriptReview(voiceFinalTranscriptBuffer);
        setTranscriptActionAvailability(true);
        setVoiceOrbState("ready", "Transcript ready", "Review below and click Send when ready.");
        showVoiceControls("transcript");
      }
    };

    instance.onerror = function (event) {
      isListening = false;
      if (event.error === "not-allowed" || event.error === "service-not-allowed") {
        manualListening = false;
        clearVoiceTimers();
      }
      if (btnStartSpeaking) btnStartSpeaking.disabled = false;
      if (btnVoiceToggle) btnVoiceToggle.disabled = false;
      if (voiceInterim) voiceInterim.textContent = "";

      if (event.error === "not-allowed" || event.error === "service-not-allowed") {
        showMicrophonePermissionWarning();
        setStatus("error", "Mic Blocked");
        setVoiceOrbState("idle", "Microphone blocked", "Allow microphone permission in your browser, or use Chat.");
        showVoiceControls("idle");
      } else if (event.error === "no-speech") {
        setStatus("ready", "No speech");
        setVoiceOrbState("listening", "No speech detected", "I did not hear words yet. Try speaking closer to the microphone.");
      } else if (event.error === "audio-capture") {
        manualListening = false;
        clearVoiceTimers();
        setStatus("error", "Mic Error");
        setVoiceOrbState("error", "Microphone unavailable", "Your browser could not capture microphone audio. Check the selected input device.");
        showVoiceControls("idle");
      } else if (event.error === "network") {
        manualListening = false;
        clearVoiceTimers();
        setStatus("error", "Voice Network Error");
        setVoiceOrbState("error", "Browser speech service unavailable", "Use Chat or Web Call while the browser speech service is unavailable.");
        showVoiceControls("idle");
      } else if (event.error !== "no-speech") {
        setStatus("ready", "Ready");
        setVoiceOrbState("idle", "Ready when you are", "Click Start Speaking to talk with the receptionist.");
        showVoiceControls("idle");
      }
    };

    instance.onend = function () {
      isListening = false;
      if (btnStartSpeaking) btnStartSpeaking.disabled = false;
      if (btnVoiceToggle) btnVoiceToggle.disabled = false;
      if (voiceInterim) voiceInterim.textContent = "";
      if (statusText && statusText.textContent === "Listening\u2026") {
        setStatus("ready", "Ready");
      }
      if (manualListening && !isSending) {
        voiceRestartTimer = setTimeout(function () {
          if (recognition && manualListening && !isListening && !isSending) {
            try { recognition.start(); } catch (err) {
              manualListening = false;
              clearVoiceTimers();
              console.warn("Speech recognition restart failed:", err);
              setStatus("error", "Voice Restart Failed");
              setVoiceOrbState("error", "Microphone restart failed", "Click Start Speaking again or use Chat.");
              showVoiceControls("idle");
            }
          }
        }, 250);
      }
    };

    return instance;
  }

  /* ─────────────────────────────────────────────────────────
     SEND MESSAGE
  ───────────────────────────────────────────────────────── */

  async function sendMessage(text) {
    const trimmed = (text || "").trim();
    if (!trimmed || isSending) return;

    isSending = true;

    // Stop active recognition
    stopRecognitionFor("send");

    // Switch to Chat view to show the conversation
    if (currentMode === "voice") {
      switchMode("chat");
    }

    appendMessage("You", trimmed);
    if (messageInput) messageInput.value = "";
    // Do not hide voiceTranscriptBox here; it resets on send via resetVoiceTranscriptBuffers
    if (btnSend) btnSend.disabled = true;
    if (messageInput) messageInput.disabled = true;

    setLoading(true);
    setStatus("sending", "Sending…");

    const payload = { message: trimmed };
    if (currentThreadId) {
      payload.thread_id = currentThreadId;
    }

    const controller = new AbortController();
    const timeoutId = setTimeout(function () { controller.abort(); }, REQUEST_TIMEOUT_MS);

    try {
      const response = await fetch(AGENT_MESSAGE_ENDPOINT, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Accept": "application/json",
        },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });

      clearTimeout(timeoutId);

      if (!response.ok) {
        let detail = "Request failed.";
        try {
          const errData = await response.json();
          if (errData && errData.detail) {
            detail = typeof errData.detail === "string" ? errData.detail : JSON.stringify(errData.detail);
          }
        } catch (_) {}
        throw new Error("HTTP " + response.status + ": " + detail);
      }

      const data = await response.json();

      if (!data.response || !data.thread_id) {
        throw new Error("Invalid response format from backend.");
      }

      // Persist thread ID
      currentThreadId = data.thread_id;
      sessionStorage.setItem(STORAGE_KEY_THREAD, data.thread_id);

      appendMessage("Receptionist", data.response);
      speakResponse(data.response);
      setStatus("ready", "Ready");

    } catch (error) {
      clearTimeout(timeoutId);
      console.error("Agent error:", error);
      const msg = error.name === "AbortError"
        ? "Request timed out after 30 seconds. Please try again."
        : error.message;
      appendMessage("Notice", msg);
      setStatus("error", "Error");
      if (currentMode === "voice") {
        setVoiceOrbState("idle", "Request failed", "Please try again.");
        showVoiceControls("idle");
      }
    } finally {
      resetRequestState();
    }
  }

  /* ─────────────────────────────────────────────────────────
     NEW CONVERSATION
  ───────────────────────────────────────────────────────── */

  function resetConversation() {
    // Stop TTS
    if (window.speechSynthesis) {
      window.speechSynthesis.cancel();
    }
    isAssistantSpeaking = false;
    stopRealtimeWebCall();
    stopRecognitionFor("new-conversation");

    // Clear thread and transcript from session
    currentThreadId = null;
    sessionStorage.removeItem(STORAGE_KEY_THREAD);
    sessionStorage.removeItem(STORAGE_KEY_TRANSCRIPT);

    // Reset UI
    if (chatTranscript) chatTranscript.textContent = "";
    if (messageInput) messageInput.value = "";
    resetVoiceTranscriptBuffers();
    if (quickStartChips) quickStartChips.style.display = "flex";
    clearMicrophonePermissionWarning();
    setLoading(false);
    setStatus("ready", "Ready");
    setVoiceOrbState("idle", "Ready when you are", "Click Start Speaking to talk with the receptionist.");
    showVoiceControls("idle");

    appendMessage("Receptionist",
      "Hello! I'm your AI Appointment Receptionist. I can help you book, reschedule or cancel appointments, check services and availability, or view your appointments. How can I help you today?"
    );
  }

  /* ─────────────────────────────────────────────────────────
     START SPEAKING ACTION
  ───────────────────────────────────────────────────────── */

  async function startSpeaking() {
    cancelAssistantSpeechForBargeIn();
    clearVoiceTimers();
    if (isListening) return;
    try {
      if (await startRealtimeWebCall()) return;
    } catch (err) {
      console.warn("Realtime Web Call unavailable, falling back to browser recognition:", err);
      stopRealtimeWebCall();
    }
    if (!recognition) {
      recognition = initSpeechRecognition();
    }
    if (recognition) {
      manualListening = true;
      resetVoiceTranscriptBuffers();
      try { recognition.start(); } catch (e) {
        console.warn("Recognition already started:", e);
      }
    }
  }

  /* ─────────────────────────────────────────────────────────
     INIT
  ───────────────────────────────────────────────────────── */

  recognition = initSpeechRecognition();
  showVoiceChannel("web");

  // Restore the conversation whenever a thread_id was saved. The visible
  // transcript cache is a display convenience only — its absence (e.g. a
  // voice-only session where no message happened to render yet, or the
  // cache was cleared independently) must NOT be treated as a signal to
  // discard a live server-side conversation/thread. Only an explicit
  // "New Conversation" click may reset conversation identity.
  const savedTranscript = loadTranscriptFromStorage();
  const savedThreadId = sessionStorage.getItem(STORAGE_KEY_THREAD);

  if (savedThreadId) {
    currentThreadId = savedThreadId;
    if (chatTranscript) {
      chatTranscript.textContent = "";
      if (savedTranscript && savedTranscript.length > 0) {
        savedTranscript.forEach(function (item) {
          appendMessage(item.sender, item.text, false);
        });
      } else {
        // Thread exists server-side but nothing rendered locally yet
        // (e.g. reload right after connecting Voice, before any turn
        // completed) - reattach silently instead of losing the thread.
        appendMessage("Receptionist",
          "Welcome back! Continuing your existing conversation.", false
        );
      }
    }
    if (quickStartChips && savedTranscript && savedTranscript.length > 1) {
      quickStartChips.style.display = "none";
    }
  } else {
    // No saved thread at all: start genuinely fresh.
    currentThreadId = null;
    sessionStorage.removeItem(STORAGE_KEY_TRANSCRIPT);
    if (chatTranscript) {
      chatTranscript.textContent = "";
      appendMessage("Receptionist",
        "Hello! I'm your AI Appointment Receptionist. I can help you book, reschedule or cancel appointments, check services and availability, or view your appointments. How can I help you today?"
      );
    }
    if (quickStartChips) {
      quickStartChips.style.display = "flex";
    }
  }

  /* ─────────────────────────────────────────────────────────
     EVENT LISTENERS — Mode Tabs
  ───────────────────────────────────────────────────────── */

  if (tabChat) tabChat.addEventListener("click", function () { switchMode("chat"); });
  if (tabVoice) tabVoice.addEventListener("click", function () { switchMode("voice"); });

  /* ─────────────────────────────────────────────────────────
     EVENT LISTENERS — Voice Channel Selector
  ───────────────────────────────────────────────────────── */

  if (btnVoiceChannelWeb) {
    btnVoiceChannelWeb.addEventListener("click", function () {
      if (currentVoiceChannel !== "web") {
        showVoiceChannel("web");
      }
      // Web call button also acts as start/stop toggle
      if (isListening) {
        // Stop listening
        if (realtimeActive) {
          stopRealtimeWebCall();
          return;
        }
        manualListening = false;
        clearVoiceTimers();
        if (recognition) {
          try { recognition.stop(); } catch (_) {}
        }
        if (voiceFinalTranscriptBuffer.trim()) {
          showVoiceControls("transcript");
        } else {
          showVoiceControls("idle");
          setVoiceOrbState("idle", "Ready when you are", "Click Web call to talk with the receptionist.");
        }
      } else {
        startSpeaking();
      }
    });
  }

  // Phone Call: future channel — no fake API, no microphone, no mutation
  if (btnVoiceChannelPhone) {
    btnVoiceChannelPhone.addEventListener("click", function () {
      showVoiceChannel("phone");
    });
  }

  if (btnPhoneUseWeb) {
    btnPhoneUseWeb.addEventListener("click", function () {
      showVoiceChannel("web");
    });
  }

  if (btnPhoneUseChat) {
    btnPhoneUseChat.addEventListener("click", function () {
      switchMode("chat");
    });
  }

  /* ─────────────────────────────────────────────────────────
     EVENT LISTENERS — Voice Controls
  ───────────────────────────────────────────────────────── */

  if (btnStartSpeaking) btnStartSpeaking.addEventListener("click", startSpeaking);
  if (btnVoiceToggle) btnVoiceToggle.addEventListener("click", startSpeaking);

  if (btnStopListening) {
    btnStopListening.addEventListener("click", function () {
      manualListening = false;
      clearVoiceTimers();
      if (realtimeActive) {
        stopRealtimeWebCall();
        return;
      }
      if (recognition && isListening) {
        try { recognition.stop(); } catch (_) {}
      }
      if (voiceFinalTranscriptBuffer.trim()) {
        showVoiceControls("transcript");
      } else {
        showVoiceControls("idle");
      }
    });
  }

  if (btnSendTranscript) {
    btnSendTranscript.addEventListener("click", function () {
      if (messageInput && messageInput.value.trim()) {
        sendMessage(messageInput.value);
      }
    });
  }

  if (btnRetryVoice) {
    btnRetryVoice.addEventListener("click", function () {
      if (messageInput) messageInput.value = "";
      resetVoiceTranscriptBuffers();
      showVoiceControls("idle");
      setVoiceOrbState("idle", "Ready when you are", "Click Start Speaking to talk with the receptionist.");
    });
  }

  /* ─────────────────────────────────────────────────────────
     EVENT LISTENERS — Quick Start Chips
  ───────────────────────────────────────────────────────── */

  if (quickStartChips) {
    quickStartChips.addEventListener("click", function (e) {
      const chip = e.target.closest(".chip-btn");
      if (chip && chip.dataset.message) {
        sendMessage(chip.dataset.message);
      }
    });
  }

  /* ─────────────────────────────────────────────────────────
     EVENT LISTENERS — Chat Form
  ───────────────────────────────────────────────────────── */

  if (chatForm) {
    chatForm.addEventListener("submit", function (e) {
      e.preventDefault();
      if (messageInput) sendMessage(messageInput.value);
    });
  }

  if (messageInput) {
    messageInput.addEventListener("keydown", function (e) {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage(messageInput.value);
      }
    });
  }

  /* ─────────────────────────────────────────────────────────
     EVENT LISTENERS — Footer Controls
  ───────────────────────────────────────────────────────── */

  if (btnMute) {
    btnMute.addEventListener("click", function () {
      isMuted = !isMuted;
      if (isMuted) {
        if (window.speechSynthesis) window.speechSynthesis.cancel();
        if (muteLabel) muteLabel.textContent = "Voice replies: Muted";
        btnMute.classList.add("muted");
      } else {
        if (muteLabel) muteLabel.textContent = "Voice replies: On";
        btnMute.classList.remove("muted");
      }
    });
  }

  if (btnNewChat) {
    btnNewChat.addEventListener("click", resetConversation);
  }

})();
