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
  let currentMode = "voice";      // "chat" | "voice" — Voice is the default entry point
  // Explicit single source of truth for who is allowed to produce audible
  // assistant audio right now: "NONE" | "CHAT" | "WEBRTC". realtimeActive
  // alone is not enough - it only tracks whether a Web Call is connected,
  // not whether the browser's speechSynthesis engine is actually in a
  // state where audio is played back is guaranteed (Chrome can leave
  // speechSynthesis stuck "paused" after cancel()-heavy transitions).
  let audioOwner = "NONE";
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
  if (chatScrollContainer) {
    chatScrollContainer.addEventListener("scroll", function () {
      updateChatOverflowFade();
    });
  }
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
  const voiceOrbWrap = document.getElementById("voice-orb-wrap");
  const chatOrbSlot = document.getElementById("chat-orb-slot");
  const assistantCard = document.querySelector(".assistant-card");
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

  function liveAudioTrack(stream) {
    if (!stream) return null;
    const tracks = stream.getAudioTracks ? stream.getAudioTracks() : [];
    for (let i = 0; i < tracks.length; i += 1) {
      if (tracks[i].readyState === "live") return tracks[i];
    }
    return null;
  }

  let microphoneRequestAttempt = 0;

  function logMicrophoneDiagnostic(label, details) {
    const safeDetails = Object.assign({ timestamp: new Date().toISOString() }, details || {});
    try {
      console.info("[voice]", label, safeDetails);
    } catch (_) {}
  }

  async function acquireRealtimeMicrophone(source, existingStream) {
    const existingTrack = liveAudioTrack(existingStream || realtimeMediaStream);
    if (existingTrack) {
      logMicrophoneDiagnostic("mic_request_reused", {
        source: source,
        track_state: existingTrack.readyState,
        track_enabled: existingTrack.enabled,
      });
      clearMicrophonePermissionWarning();
      setDiagnostic("mic", "LIVE", "diag-ready");
      return existingStream || realtimeMediaStream;
    }

    const existingTracks = realtimeMediaStream && realtimeMediaStream.getAudioTracks
      ? realtimeMediaStream.getAudioTracks()
      : [];
    microphoneRequestAttempt += 1;
    logMicrophoneDiagnostic("mic_request_started", {
      source: source,
      attempt: microphoneRequestAttempt,
      existing_stream: Boolean(realtimeMediaStream),
      existing_track_state: existingTracks[0] ? existingTracks[0].readyState : null,
      existing_track_enabled: existingTracks[0] ? existingTracks[0].enabled : null,
    });

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      const track = liveAudioTrack(stream);
      logMicrophoneDiagnostic("mic_request_success", {
        source: source,
        attempt: microphoneRequestAttempt,
        track_state: track ? track.readyState : null,
        track_enabled: track ? track.enabled : null,
      });
      clearMicrophonePermissionWarning();
      setDiagnostic("mic", "LIVE", "diag-ready");
      return stream;
    } catch (err) {
      err.isMicrophoneAcquisitionError = true;
      logMicrophoneDiagnostic("mic_request_failed", {
        source: source,
        attempt: microphoneRequestAttempt,
        name: err.name || "Error",
        message: err.message || "",
      });
      throw err;
    }
  }

  let voiceVisualRaf = null;
  let smoothedVoiceLevel = 0.0;

  function startMicrophoneSignalMonitor(stream) {
    stopMicrophoneSignalMonitor();
    try {
      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      if (!AudioContextClass) return;
      realtimeSignalAnalyser = new AudioContextClass();
      const source = realtimeSignalAnalyser.createMediaStreamSource(stream);
      const analyser = realtimeSignalAnalyser.createAnalyser();
      analyser.fftSize = 256;
      analyser.smoothingTimeConstant = 0.35;
      source.connect(analyser);

      const buffer = new Uint8Array(analyser.frequencyBinCount);
      let lastDiagCheck = 0;

      function updateVoiceVisualization(timestamp) {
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
        const targetLevel = Math.min(1.0, Math.max(0.0, (rms - 0.01) * 12.0));
        smoothedVoiceLevel = smoothedVoiceLevel * 0.82 + targetLevel * 0.18;

        if (voiceOrb) {
          voiceOrb.style.setProperty("--voice-level", smoothedVoiceLevel.toFixed(3));
          voiceOrb.style.setProperty("--gradient-shift", (smoothedVoiceLevel * 30).toFixed(1) + "px");
          voiceOrb.style.setProperty("--gradient-speed", (1.0 + smoothedVoiceLevel * 2.8).toFixed(2));
          voiceOrb.style.setProperty("--inner-glow", (0.35 + smoothedVoiceLevel * 0.65).toFixed(2));
        }

        if (timestamp - lastDiagCheck > 200) {
          lastDiagCheck = timestamp;
          if (rms > 0.012) {
            setDiagnostic("signal", "DETECTED", "diag-detected");
          } else {
            setDiagnostic("signal", "WAITING", "diag-waiting");
          }
        }
        voiceVisualRaf = requestAnimationFrame(updateVoiceVisualization);
      }

      voiceVisualRaf = requestAnimationFrame(updateVoiceVisualization);
    } catch (_) {
      // Non-critical visual diagnostic feature
    }
  }

  function stopMicrophoneSignalMonitor() {
    if (voiceVisualRaf) {
      cancelAnimationFrame(voiceVisualRaf);
      voiceVisualRaf = null;
    }
    if (realtimeSignalInterval) {
      clearInterval(realtimeSignalInterval);
      realtimeSignalInterval = null;
    }
    if (realtimeSignalAnalyser) {
      try { realtimeSignalAnalyser.close(); } catch (_) {}
      realtimeSignalAnalyser = null;
    }
    smoothedVoiceLevel = 0.0;
    if (voiceOrb) {
      voiceOrb.style.setProperty("--voice-level", "0");
      voiceOrb.style.setProperty("--gradient-shift", "0px");
      voiceOrb.style.setProperty("--gradient-speed", "1");
      voiceOrb.style.setProperty("--inner-glow", "0.35");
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
    // Apply immediately, synchronously, in addition to the rAF/timeout
    // chain below. requestAnimationFrame does not fire at all while a
    // tab is backgrounded/not visible, so relying on it alone could
    // leave the transcript short of the bottom until the tab regains
    // focus. The rAF/timeout calls remain to catch late layout shifts
    // (webfonts, structured-content rendering) once the tab is visible.
    scrollTarget.scrollTop = scrollTarget.scrollHeight;
    window.requestAnimationFrame(function () {
      scrollTarget.scrollTop = scrollTarget.scrollHeight;
      window.requestAnimationFrame(function () {
        scrollTarget.scrollTop = scrollTarget.scrollHeight;
        updateChatOverflowFade();
      });
      window.setTimeout(function () {
        scrollTarget.scrollTop = scrollTarget.scrollHeight;
        updateChatOverflowFade();
      }, 0);
    });
  }

  // The top-edge fade is a pure overflow treatment, not a permanent
  // decoration: it must stay off whenever everything fits in the viewport
  // (nothing to hide) and whenever the user has scrolled all the way up
  // to the oldest message (nothing above it left to imply). It only turns
  // on once content has genuinely scrolled past the top edge.
  function updateChatOverflowFade() {
    if (!chatScrollContainer) return;
    const hasOverflow = chatScrollContainer.scrollHeight > chatScrollContainer.clientHeight + 1;
    const scrolledPastTop = chatScrollContainer.scrollTop > 8;
    chatScrollContainer.classList.toggle("has-overflow-top", hasOverflow && scrolledPastTop);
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
    if (voiceOrb) {
      // Preserve the in-flight marker if a shared-element transition is
      // currently moving this same node between Voice and Chat.
      const isFlying = voiceOrb.classList.contains("orb-flying");
      voiceOrb.className = "voice-orb state-" + stateClass + (isFlying ? " orb-flying" : "");
    }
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

  let modeTransitionTimer = null;
  const ORB_FLIGHT_MS = 420;

  // Shared-element (FLIP) orb transition: the SAME #voice-orb DOM node is
  // physically moved between its large Voice slot and the small Chat
  // header slot, so the user sees one living object travel and resize
  // rather than two independently faded orbs. FLIP = measure First
  // position, Last position (after the DOM move), compute the Invert
  // transform, then transition to identity ("Play").
  function animateSharedOrbTransition(direction) {
    if (!voiceOrb || !voiceOrbWrap || !chatOrbSlot) return;
    const targetSlot = direction === "toChat" ? chatOrbSlot : voiceOrbWrap;
    const reduceMotion = window.matchMedia &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    if (reduceMotion) {
      targetSlot.appendChild(voiceOrb);
      return;
    }

    const firstRect = voiceOrb.getBoundingClientRect();
    targetSlot.appendChild(voiceOrb);
    const lastRect = voiceOrb.getBoundingClientRect();
    if (!lastRect.width || !lastRect.height) return;

    const dx = (firstRect.left + firstRect.width / 2) - (lastRect.left + lastRect.width / 2);
    const dy = (firstRect.top + firstRect.height / 2) - (lastRect.top + lastRect.height / 2);
    const scale = firstRect.width / lastRect.width;

    voiceOrb.classList.add("orb-flying");
    voiceOrb.style.transition = "none";
    voiceOrb.style.transform = "translate(" + dx + "px, " + dy + "px) scale(" + scale + ")";
    // Force a reflow so the browser commits the starting transform before
    // the transition below is applied — otherwise both are batched and
    // no animation plays.
    void voiceOrb.offsetWidth;
    voiceOrb.style.transition = "transform " + ORB_FLIGHT_MS + "ms cubic-bezier(0.22, 0.8, 0.3, 1)";
    voiceOrb.style.transform = "translate(0px, 0px) scale(1)";

    window.setTimeout(function () {
      voiceOrb.style.transition = "";
      voiceOrb.style.transform = "";
      voiceOrb.classList.remove("orb-flying");
    }, ORB_FLIGHT_MS + 20);
  }

  function switchMode(mode) {
    if (currentMode === mode) return;
    const direction = mode === "chat" ? "toChat" : "toVoice";
    currentMode = mode;

    // Voice -> Chat: the active Web Call is the current assistant-audio
    // owner. Stop it (flushes queued playback, pauses/clears the remote
    // WebRTC audio element, closes the peer connection) before Chat is
    // shown, so the old call can never keep speaking in the background
    // while the customer is now looking at Chat. This reuses the same
    // comprehensive teardown Stop Web Call already uses - conversation
    // state (currentThreadId) is untouched by it, only the transport.
    if (mode === "chat") {
      audioOwner = "NONE";
      if (realtimeActive) {
        stopRealtimeWebCall();
      }
      // Belt-and-suspenders against the Chrome stuck-paused speechSynthesis
      // bug (see speakResponse): clear any stale utterance from before the
      // switch and explicitly resume if the engine reports paused, so the
      // very next Chat response is guaranteed to be audible with Sound On.
      if ("speechSynthesis" in window) {
        window.speechSynthesis.cancel();
        if (window.speechSynthesis.paused) {
          window.speechSynthesis.resume();
        }
      }
      audioOwner = "CHAT";
    } else if (mode === "voice") {
      audioOwner = "NONE";
      if ("speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
    }

    if (modeTransitionTimer) {
      clearTimeout(modeTransitionTimer);
      modeTransitionTimer = null;
    }

    if (mode === "chat") {
      tabChat.classList.add("active");
      tabChat.setAttribute("aria-selected", "true");
      tabVoice.classList.remove("active");
      tabVoice.setAttribute("aria-selected", "false");
    } else {
      tabVoice.classList.add("active");
      tabVoice.setAttribute("aria-selected", "true");
      tabChat.classList.remove("active");
      tabChat.setAttribute("aria-selected", "false");
    }

    const outgoingView = mode === "chat" ? viewVoice : viewChat;
    const incomingView = mode === "chat" ? viewChat : viewVoice;

    // Voice <-> Chat is a channel switch on ONE continuous receptionist,
    // not a page swap. Both views are briefly overlaid (absolute, same
    // box) so the shared orb has real positions in both places at once
    // with no layout jump, while the surrounding content cross-fades.
    outgoingView.classList.add("view-overlay", "view-fading-out");
    incomingView.hidden = false;
    incomingView.classList.add("active-view", "view-overlay", "view-fading-in");

    // Let the outgoing card clip normally again once the orb has landed;
    // while it's mid-flight it must not be cut off by the chat card's
    // rounded-corner overflow clipping.
    if (assistantCard) assistantCard.classList.add("orb-transit");

    animateSharedOrbTransition(direction);

    // Remove the fade-in starting class via rAF (normal path) with a
    // setTimeout backstop — belt-and-suspenders so the incoming view
    // can never get stuck at opacity:0 if a single rAF callback is ever
    // delayed or coalesced (e.g. the tab was momentarily backgrounded).
    let fadeInCleared = false;
    function clearFadeIn() {
      if (fadeInCleared) return;
      fadeInCleared = true;
      incomingView.classList.remove("view-fading-in");
    }
    window.requestAnimationFrame(clearFadeIn);
    window.setTimeout(clearFadeIn, 50);

    if (mode === "chat") {
      scrollTranscriptToLatest();
    } else {
      showVoiceChannel(currentVoiceChannel);
    }

    modeTransitionTimer = setTimeout(function () {
      outgoingView.hidden = true;
      outgoingView.classList.remove("active-view", "view-overlay", "view-fading-out");
      incomingView.classList.remove("view-overlay");
      if (assistantCard) assistantCard.classList.remove("orb-transit");
      modeTransitionTimer = null;
    }, ORB_FLIGHT_MS + 60);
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
      // Read the original raw text (see appendMessage) rather than the
      // rendered DOM — a structured assistant message spans multiple
      // nodes (intro text, a <dl> or <ol>, trailing text) and scraping
      // just ".message-text" would silently drop the list/table content.
      const rawText = bubble.dataset.rawText;
      if (senderEl && rawText !== undefined) {
        items.push({
          sender: senderEl.textContent,
          text: rawText,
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

  // Older messages are NOT dimmed by index/age. Fading only happens when a
  // message physically scrolls into the top edge of the viewport — that is
  // a pure CSS mask on the scroll container (see .chat-section in
  // style.css), so there is no per-message opacity bookkeeping to do here.

  function isScrollNearBottom(el, thresholdPx) {
    if (!el) return true;
    return (el.scrollHeight - el.scrollTop - el.clientHeight) <= thresholdPx;
  }

  /* ─────────────────────────────────────────────────────────
     STRUCTURED ASSISTANT TEXT — display formatting only.
     Every node below is built with createElement/textContent only — raw
     HTML assignment is never used — so model/user text can never be
     interpreted as markup —
     this only detects plain-text SHAPES (numbered options, "Key: value"
     confirmation lines) to lay them out more readably. No value is ever
     invented or altered; only how it's arranged on screen changes.
  ───────────────────────────────────────────────────────── */

  function detectNumberedList(text) {
    const re = /(?:^|\s)(\d{1,2})\.\s+/g;
    const matches = [];
    let m;
    while ((m = re.exec(text)) !== null) matches.push(m);
    if (matches.length < 3) return null;
    const intro = text.slice(0, matches[0].index).trim();
    const items = [];
    for (let i = 0; i < matches.length; i += 1) {
      const start = matches[i].index + matches[i][0].length;
      const end = i + 1 < matches.length ? matches[i + 1].index : text.length;
      const item = text.slice(start, end).trim();
      if (item) items.push(item);
    }
    if (items.length < 3) return null;
    return { intro: intro, items: items };
  }

  function detectKeyValueLines(text) {
    const lines = text.split(/\r?\n/).map(function (l) { return l.trim(); }).filter(Boolean);
    if (lines.length < 2) return null;
    const kvPattern = /^([A-Za-z][A-Za-z /]{1,24}):\s+(.+)$/;
    let matchCount = 0;
    lines.forEach(function (line) {
      if (kvPattern.test(line)) matchCount += 1;
    });
    if (matchCount < 3) return null;

    const introLines = [];
    const pairs = [];
    const trailingLines = [];
    let seenPair = false;
    lines.forEach(function (line) {
      const match = line.match(kvPattern);
      if (match) {
        seenPair = true;
        pairs.push([match[1], match[2]]);
      } else if (!seenPair) {
        introLines.push(line);
      } else {
        trailingLines.push(line);
      }
    });
    return { intro: introLines.join(" "), pairs: pairs, trailing: trailingLines.join(" ") };
  }

  function appendPlainText(container, text) {
    const textDiv = document.createElement("div");
    textDiv.className = "message-text";
    textDiv.textContent = text;
    container.appendChild(textDiv);
  }

  function renderAssistantContent(container, text) {
    const kv = detectKeyValueLines(text);
    if (kv) {
      if (kv.intro) appendPlainText(container, kv.intro);
      const dl = document.createElement("dl");
      dl.className = "message-kv";
      kv.pairs.forEach(function (pair) {
        const dt = document.createElement("dt");
        dt.textContent = pair[0];
        const dd = document.createElement("dd");
        dd.textContent = pair[1];
        dl.appendChild(dt);
        dl.appendChild(dd);
      });
      container.appendChild(dl);
      if (kv.trailing) appendPlainText(container, kv.trailing);
      return;
    }

    const list = detectNumberedList(text);
    if (list) {
      if (list.intro) appendPlainText(container, list.intro);
      const ol = document.createElement("ol");
      ol.className = "message-list";
      list.items.forEach(function (item) {
        const li = document.createElement("li");
        li.textContent = item;
        ol.appendChild(li);
      });
      container.appendChild(ol);
      return;
    }

    appendPlainText(container, text);
  }

  function appendMessage(sender, text, shouldSave) {
    if (!chatTranscript) return;

    // Capture "was the user already at the bottom?" BEFORE the DOM
    // mutation below, not after. Checking it afterward (as this used to)
    // measures scrollHeight against a stale scrollTop that hasn't caught
    // up yet, and — worse — a tall structured message (a 10-item list, a
    // confirmation table) can by itself push the computed distance past
    // the threshold, incorrectly concluding the user had scrolled away
    // and skipping the auto-follow entirely.
    const isUser = sender === "You";
    const shouldFollow = isUser || isScrollNearBottom(chatScrollContainer, 140);

    const bubble = document.createElement("div");
    bubble.className = "message-bubble " + (isUser ? "user-bubble" : "assistant-bubble") + " msg-enter";

    if (!isUser) {
      const avatarDiv = document.createElement("div");
      avatarDiv.className = "message-avatar";
      avatarDiv.setAttribute("aria-hidden", "true");
      bubble.appendChild(avatarDiv);
    }

    // Keep the raw text as sent/received so session-storage restore and
    // structured re-rendering never depend on scraping the rendered DOM
    // (which, for a structured assistant message, spans several nodes).
    bubble.dataset.rawText = text;

    const contentDiv = document.createElement("div");
    contentDiv.className = "message-content";

    const senderDiv = document.createElement("div");
    senderDiv.className = "message-sender";
    senderDiv.textContent = sender;
    contentDiv.appendChild(senderDiv);

    if (isUser) {
      appendPlainText(contentDiv, text);
    } else {
      renderAssistantContent(contentDiv, text);
    }

    bubble.appendChild(contentDiv);
    chatTranscript.appendChild(bubble);

    // Drop the entrance class once its CSS animation finishes.
    // animationend fires reliably even if the tab was backgrounded when
    // the message arrived, unlike a requestAnimationFrame-based toggle.
    bubble.addEventListener("animationend", function onEnterDone() {
      bubble.classList.remove("msg-enter");
      bubble.removeEventListener("animationend", onEnterDone);
    });

    // Hide suggestion chips once real interaction begins (more than 1 message or user message)
    if (quickStartChips) {
      if (chatTranscript.children.length > 1 || isUser) {
        quickStartChips.style.display = "none";
      }
    }

    if (shouldSave !== false) {
      saveTranscriptToStorage();
    }

    // Follow the latest exchange automatically, but don't yank the view
    // out from under someone who has intentionally scrolled up to read
    // history — unless it's their own message, which they always expect
    // to see land at the bottom. Uses the pre-mutation snapshot above,
    // and also covers structured content (a rendered list/table is just
    // part of this same bubble, so scrolling to the bubble scrolls to it).
    if (shouldFollow) {
      scrollTranscriptToLatest();
    }
    updateChatOverflowFade();
  }

  /* ─────────────────────────────────────────────────────────
     SPEECH SYNTHESIS (TTS)
  ───────────────────────────────────────────────────────── */

  function speakResponse(text) {
    // A live Web Call (WebRTC or WebSocket realtime transport) already owns
    // assistant audio playback via its own pipeline (Kokoro over the native
    // RTP track, or decoded PCM deltas over Web Audio). Browser
    // speechSynthesis must never ALSO read the same reply aloud in that
    // case - that produced two independent, unsynchronized assistant
    // voices speaking simultaneously, exactly what the human tester heard
    // when switching between Chat and Web Call.
    // Lightweight, PII-free lifecycle instrumentation for diagnosing the
    // "Chat responses appear but nothing is audible" defect class - never
    // logs response text, only which stage speak() actually reached.
    console.info("chat_tts_requested", {
      audioOwner: audioOwner,
      realtimeActive: realtimeActive,
      isMuted: isMuted,
      synthesisPaused: ("speechSynthesis" in window) ? window.speechSynthesis.paused : null,
      synthesisSpeaking: ("speechSynthesis" in window) ? window.speechSynthesis.speaking : null,
    });
    if (isMuted || !("speechSynthesis" in window) || realtimeActive || audioOwner === "WEBRTC") {
      console.info("chat_tts_skipped", {
        reason: isMuted ? "muted" : !("speechSynthesis" in window) ? "no_speechSynthesis"
          : realtimeActive ? "realtime_active" : "webrtc_owns_audio",
      });
      return;
    }
    try {
      window.speechSynthesis.cancel();
      // Chrome can leave the speechSynthesis engine stuck in a "paused"
      // state after heavy cancel()/speak() churn (e.g. repeated Voice<->Chat
      // switching) - once paused, speak() silently queues the utterance
      // without ever producing audible sound until resume() is called.
      // This is the root cause behind "Chat responses appear but nothing is
      // heard" after a Voice -> Chat switch: WebRTC teardown correctly runs,
      // but the browser's own TTS engine was left paused from an earlier
      // cancel() and never explicitly resumed.
      if (window.speechSynthesis.paused) {
        window.speechSynthesis.resume();
      }
      const utterance = new SpeechSynthesisUtterance(stripMarkdown(text));
      utterance.rate = 1.0;
      utterance.pitch = 1.0;
      utterance.lang = "en-US";

      utterance.onstart = function () {
        console.info("chat_tts_started");
        isAssistantSpeaking = true;
        if (currentMode === "voice") {
          setVoiceOrbState("speaking", "Speaking…", "Your receptionist is reading the response.");
        }
      };

      utterance.onend = function () {
        console.info("chat_tts_ended");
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

      utterance.onerror = function (event) {
        console.warn("chat_tts_error", { error: event && event.error });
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

  function syncRealtimeRemoteAudioMute() {
    if (realtimeRemoteAudio) {
      realtimeRemoteAudio.muted = isMuted;
      realtimeRemoteAudio.volume = isMuted ? 0 : 1;
    }
  }

  function attemptRealtimeRemoteAudioPlayback(source) {
    if (!realtimeRemoteAudio || isMuted) return;
    try {
      const playPromise = realtimeRemoteAudio.play();
      if (playPromise && typeof playPromise.catch === "function") {
        playPromise.catch(function (err) {
          setDiagnostic("audio_out", "PLAY BLOCKED", "diag-error");
          console.warn("Realtime remote audio playback failed:", {
            source: source,
            name: err && err.name,
            message: err && err.message,
          });
        });
      }
    } catch (err) {
      setDiagnostic("audio_out", "PLAY ERROR", "diag-error");
      console.warn("Realtime remote audio playback error:", {
        source: source,
        name: err && err.name,
        message: err && err.message,
      });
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
    audioOwner = "WEBRTC";
    realtimeTransport = "webrtc";
    setDiagnostic("webrtc", "CONNECTING", "diag-connecting");
    setDiagnostic("mic", "PROMPT", "diag-waiting");
    setVoiceOrbState("connecting", "Connecting\u2026", "Requesting microphone permission.");
    showVoiceControls("listening");

    try {
      realtimeMediaStream = await acquireRealtimeMicrophone("web_call_webrtc");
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
      updateVoiceTranscriptReview("Microphone unavailable. Retry Web Call or continue in Chat.");
      setTranscriptActionAvailability(false);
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
        realtimeRemoteAudio.playsInline = true;
        realtimeRemoteAudio.controls = false;
        realtimeRemoteAudio.style.display = "none";
        syncRealtimeRemoteAudioMute();
        document.body.appendChild(realtimeRemoteAudio);
      }
      if (event.streams && event.streams[0]) {
        realtimeRemoteAudio.srcObject = event.streams[0];
        syncRealtimeRemoteAudioMute();
        attemptRealtimeRemoteAudioPlayback("webrtc_ontrack");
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
    syncRealtimeRemoteAudioMute();
    attemptRealtimeRemoteAudioPlayback("generation_unmute");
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

  async function startRealtimeWebSocketCall(existingStream) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || !window.WebSocket) {
      setDiagnostic("mic", "UNSUPPORTED", "diag-error");
      return false;
    }
    if (realtimeStartInProgress || realtimeActive) return true;
    realtimeStartInProgress = true;
    clearMicrophonePermissionWarning();
    stopRealtimePlaybackForGeneration();
    realtimeActive = true;
    audioOwner = "WEBRTC";
    realtimeTransport = "websocket";
    realtimeSequence = 0;
    try {
      realtimeMediaStream = await acquireRealtimeMicrophone(
        "web_call_websocket",
        existingStream
      );
    } catch (err) {
      realtimeStartInProgress = false;
      realtimeActive = false;
      realtimeTransport = null;
      if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
        setDiagnostic("mic", "BLOCKED", "diag-blocked");
        showMicrophonePermissionWarning();
      } else if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
        setDiagnostic("mic", "NOT FOUND", "diag-error");
      } else if (err.name === "NotReadableError" || err.name === "TrackStartError") {
        setDiagnostic("mic", "NOT READABLE", "diag-error");
      } else if (err.name === "AbortError") {
        setDiagnostic("mic", "ABORTED", "diag-error");
      } else {
        setDiagnostic("mic", "UNAVAILABLE", "diag-error");
      }
      setVoiceOrbState("idle", "Microphone unavailable", "Retry Web Call or continue in Chat.");
      updateVoiceTranscriptReview("Microphone unavailable. Retry Web Call or continue in Chat.");
      setTranscriptActionAvailability(false);
      showVoiceControls("idle");
      throw err;
    }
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

  // A lighter teardown than stopRealtimeWebCall(): used only when the
  // WebRTC peer connection/signaling failed but the microphone itself is
  // fine. Preserves realtimeMediaStream (and its already-attached
  // analyser) so the WebSocket fallback can reuse it instead of stopping
  // the track and immediately requesting a new one — back-to-back
  // getUserMedia() calls on the same device are a known source of
  // transient "Microphone unavailable" errors in Chrome.
  function teardownFailedWebRtcSignaling() {
    realtimeStartInProgress = false;
    realtimeActive = false;
    realtimeTransport = null;
    if (realtimeDataChannel) {
      try { realtimeDataChannel.close(); } catch (_) {}
      realtimeDataChannel = null;
    }
    if (realtimePeerConnection) {
      try { realtimePeerConnection.close(); } catch (_) {}
      realtimePeerConnection = null;
    }
    if (realtimeRemoteAudio) {
      try { realtimeRemoteAudio.pause(); } catch (_) {}
      realtimeRemoteAudio.srcObject = null;
      try { realtimeRemoteAudio.remove(); } catch (_) {}
      realtimeRemoteAudio = null;
    }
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
        const liveMicStream = (realtimeMediaStream &&
          realtimeMediaStream.getAudioTracks().some(function (track) { return track.readyState === "live"; }))
          ? realtimeMediaStream
          : null;
        if (liveMicStream) {
          teardownFailedWebRtcSignaling();
          return startRealtimeWebSocketCall(liveMicStream);
        }
        if (err && err.isMicrophoneAcquisitionError) {
          stopRealtimeWebCall();
          throw err;
        }
        stopRealtimeWebCall();
      }
    }
    return startRealtimeWebSocketCall();
  }

  function stopRealtimeWebCall() {
    realtimeStartInProgress = false;
    realtimeActive = false;
    // switchMode() sets audioOwner to CHAT right after calling this when
    // entering Chat; otherwise WebRTC was the owner and stopping it means
    // nobody owns audio until something else claims it.
    if (audioOwner === "WEBRTC") audioOwner = "NONE";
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
      try { realtimeRemoteAudio.remove(); } catch (_) {}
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
    if (realtimeAudioContext) {
      try { realtimeAudioContext.close(); } catch (_) {}
      realtimeAudioContext = null;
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
    setVoiceOrbState("idle", "Ready when you are", "Click Web call to talk with the receptionist.");
    if (btnVoiceChannelWeb) {
      btnVoiceChannelWeb.classList.remove("listening");
      btnVoiceChannelWeb.setAttribute("aria-label", "Start Web Voice session");
    }
    showVoiceControls("idle");
  }

  function cancelAssistantSpeechForBargeIn() {
    audioOwner = "NONE";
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
        // Never leave the "Listening..." placeholder showing next to an
        // error state — replace it with the same error the orb/status
        // are reporting so the UI never contradicts itself.
        updateVoiceTranscriptReview("Microphone unavailable. Retry Web Call or continue in Chat.");
        setTranscriptActionAvailability(false);
        showVoiceControls("idle");
      } else if (event.error === "no-speech") {
        setStatus("ready", "No speech");
        setVoiceOrbState("listening", "No speech detected", "I did not hear words yet. Try speaking closer to the microphone.");
      } else if (event.error === "audio-capture") {
        manualListening = false;
        clearVoiceTimers();
        setStatus("error", "Mic Error");
        setVoiceOrbState("error", "Microphone unavailable", "Your browser could not capture microphone audio. Check the selected input device.");
        updateVoiceTranscriptReview("Microphone unavailable. Retry Web Call or continue in Chat.");
        setTranscriptActionAvailability(false);
        showVoiceControls("idle");
      } else if (event.error === "network") {
        manualListening = false;
        clearVoiceTimers();
        setStatus("error", "Voice Network Error");
        setVoiceOrbState("error", "Browser speech service unavailable", "Use Chat or Web Call while the browser speech service is unavailable.");
        updateVoiceTranscriptReview("Microphone unavailable. Retry Web Call or continue in Chat.");
        setTranscriptActionAvailability(false);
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
    audioOwner = currentMode === "chat" ? "CHAT" : "NONE";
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
        setVoiceOrbState("ready", "Transcript ready", "Review below and click Send when ready.");
      } else {
        showVoiceControls("idle");
        setVoiceOrbState("idle", "Ready when you are", "Click Start Speaking to talk with the receptionist.");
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
      // Apply immediately to any live WebRTC voice audio, not just future
      // TTS/WebSocket playback — this element previously ignored Sound On
      // entirely, so Voice mode replies always played (or, if a barge-in
      // mute had fired, could stay silently muted) regardless of the toggle.
      syncRealtimeRemoteAudioMute();
      if (isMuted) {
        if (window.speechSynthesis) window.speechSynthesis.cancel();
        if (muteLabel) muteLabel.textContent = "Sound Off";
        btnMute.classList.add("muted");
      } else {
        if (muteLabel) muteLabel.textContent = "Sound On";
        btnMute.classList.remove("muted");
        attemptRealtimeRemoteAudioPlayback("sound_toggle");
      }
    });
  }

  if (btnNewChat) {
    btnNewChat.addEventListener("click", resetConversation);
  }

})();
