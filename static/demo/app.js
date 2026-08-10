/**
 * Browser Voice Demonstration Client Logic
 * Reuses existing FastAPI POST /agent/message backend.
 */

(function () {
  "use strict";

  const STORAGE_KEY_THREAD = "appointment_thread_id";
  const REQUEST_TIMEOUT_MS = 30000;

  // Application State
  let currentThreadId = sessionStorage.getItem(STORAGE_KEY_THREAD) || null;
  let isListening = false;
  let isMuted = false;
  let isSending = false;
  let recognition = null;

  // DOM Elements
  const statusIndicator = document.getElementById("status-indicator");
  const statusText = document.getElementById("status-text");
  const bannerUnsupported = document.getElementById("banner-unsupported");
  const bannerPermission = document.getElementById("banner-permission");
  const chatTranscript = document.getElementById("chat-transcript");
  const loadingIndicator = document.getElementById("loading-indicator");
  const chatForm = document.getElementById("chat-form");
  const messageInput = document.getElementById("message-input");
  const btnSend = document.getElementById("btn-send");
  const btnStartSpeaking = document.getElementById("btn-start-speaking");
  const btnStopListening = document.getElementById("btn-stop-listening");
  const btnMute = document.getElementById("btn-mute");
  const muteLabel = document.getElementById("mute-label");
  const btnNewChat = document.getElementById("btn-new-chat");
  const voiceInterim = document.getElementById("voice-interim");

  // Endpoint configuration - relative URL only
  const AGENT_MESSAGE_ENDPOINT = "/agent/message";

  function setLoading(isLoading) {
    loadingIndicator.hidden = !isLoading;
    loadingIndicator.setAttribute("aria-hidden", String(!isLoading));
  }

  function showUnsupportedWarning() {
    bannerUnsupported.hidden = false;
    bannerPermission.hidden = true;
  }

  function showMicrophonePermissionWarning() {
    bannerUnsupported.hidden = true;
    bannerPermission.hidden = false;
  }

  function clearMicrophonePermissionWarning() {
    bannerPermission.hidden = true;
  }

  function setSpeechRecognitionAvailable(isAvailable) {
    if (isAvailable) {
      bannerUnsupported.hidden = true;
      return;
    }

    showUnsupportedWarning();
  }

  function resetRequestState() {
    isSending = false;
    btnSend.disabled = false;
    messageInput.disabled = false;
    setLoading(false);
  }

  function scrollTranscriptToLatest() {
    window.requestAnimationFrame(function () {
      chatTranscript.scrollTop = chatTranscript.scrollHeight;
    });
  }

  setLoading(false);
  clearMicrophonePermissionWarning();

  /**
   * Update Status Pill UI
   */
  function setStatus(state, text) {
    statusIndicator.className = `status-pill status-${state}`;
    statusText.textContent = text;
  }

  /**
   * Clean Markdown formatting before rendering or reading aloud
   */
  function stripMarkdown(text) {
    if (!text) return "";
    return text
      .replace(/\*\*(.*?)\*\*/g, "$1") // Bold
      .replace(/\*(.*?)\*/g, "$1")     // Italics
      .replace(/`(.*?)`/g, "$1")       // Inline Code
      .replace(/^#+\s+/gm, "")         // Headers
      .replace(/^[-*+]\s+/gm, "")      // Bullet points
      .trim();
  }

  /**
   * Append a message bubble to the chat transcript using textContent strictly
   */
  function appendMessage(sender, text) {
    const bubble = document.createElement("div");
    const isUser = sender === "You";
    bubble.className = `message-bubble ${isUser ? "user-bubble" : "assistant-bubble"}`;

    const senderDiv = document.createElement("div");
    senderDiv.className = "message-sender";
    senderDiv.textContent = sender;

    const textDiv = document.createElement("div");
    textDiv.className = "message-text";
    textDiv.textContent = text;

    bubble.appendChild(senderDiv);
    bubble.appendChild(textDiv);
    chatTranscript.appendChild(bubble);

    scrollTranscriptToLatest();
  }

  /**
   * Initialize Web Speech Recognition
   */
  function initSpeechRecognition() {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;

    if (!SpeechRecognition) {
      setSpeechRecognitionAvailable(false);
      btnStartSpeaking.disabled = true;
      btnStopListening.disabled = true;
      return null;
    }

    setSpeechRecognitionAvailable(true);

    const instance = new SpeechRecognition();
    instance.continuous = false;
    instance.interimResults = true;
    instance.lang = "en-US";

    instance.onstart = function () {
      isListening = true;
      clearMicrophonePermissionWarning();
      btnStartSpeaking.disabled = true;
      btnStopListening.disabled = false;
      setStatus("listening", "Listening...");
      voiceInterim.textContent = "Listening to speech...";
    };

    instance.onresult = function (event) {
      let interimTranscript = "";
      let finalTranscript = "";

      for (let i = event.resultIndex; i < event.results.length; ++i) {
        const transcript = event.results[i][0].transcript;
        if (event.results[i].isFinal) {
          finalTranscript += transcript;
        } else {
          interimTranscript += transcript;
        }
      }

      if (interimTranscript) {
        voiceInterim.textContent = `"...${interimTranscript}"`;
      }

      if (finalTranscript) {
        // Voice recognition strictly populates text input and NEVER auto-sends
        messageInput.value = finalTranscript;
        voiceInterim.textContent = "";
      }
    };

    instance.onerror = function (event) {
      isListening = false;
      btnStartSpeaking.disabled = false;
      btnStopListening.disabled = true;
      voiceInterim.textContent = "";

      if (event.error === "not-allowed" || event.error === "service-not-allowed") {
        showMicrophonePermissionWarning();
        setStatus("error", "Mic Permission Denied");
      } else if (event.error !== "no-speech") {
        setStatus("ready", "Ready");
      }
    };

    instance.onend = function () {
      isListening = false;
      btnStartSpeaking.disabled = false;
      btnStopListening.disabled = true;
      voiceInterim.textContent = "";
      if (statusText.textContent === "Listening...") {
        setStatus("ready", "Ready");
      }
    };

    return instance;
  }

  /**
   * Speak response using Web Speech Synthesis
   */
  function speakResponse(text) {
    if (isMuted || !("speechSynthesis" in window)) {
      return;
    }

    try {
      window.speechSynthesis.cancel(); // Stop any ongoing playback
      const cleanText = stripMarkdown(text);
      const utterance = new SpeechSynthesisUtterance(cleanText);
      utterance.rate = 1.0;
      utterance.pitch = 1.0;
      utterance.lang = "en-US";
      window.speechSynthesis.speak(utterance);
    } catch (err) {
      console.warn("Speech synthesis unavailable or failed:", err);
    }
  }

  /**
   * Send message to backend agent API
   */
  async function sendMessage(text) {
    const trimmed = text.trim();
    if (!trimmed || isSending) return;

    isSending = true;

    // Stop active listening if running
    if (recognition && isListening) {
      try {
        recognition.stop();
      } catch (_) {}
    }

    // Add user message to UI
    appendMessage("You", trimmed);
    messageInput.value = "";
    btnSend.disabled = true;
    messageInput.disabled = true;
    setLoading(true);
    setStatus("sending", "Sending...");

    const payload = { message: trimmed };
    if (currentThreadId) {
      payload.thread_id = currentThreadId;
    }

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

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
        throw new Error(`HTTP ${response.status}: ${detail}`);
      }

      const data = await response.json();

      if (!data.response || !data.thread_id) {
        throw new Error("Invalid response format received from backend.");
      }

      // Update and persist thread ID in sessionStorage
      currentThreadId = data.thread_id;
      sessionStorage.setItem(STORAGE_KEY_THREAD, data.thread_id);

      // Append assistant message
      appendMessage("Receptionist", data.response);

      // Trigger TTS playback
      speakResponse(data.response);

      setStatus("ready", "Ready");
    } catch (error) {
      clearTimeout(timeoutId);
      console.error("Agent communication error:", error);
      const errorMessage = error.name === "AbortError"
        ? "Request timed out after 30 seconds."
        : error.message;
      appendMessage("System Error", `Unable to process request: ${errorMessage}`);
      setStatus("error", "Backend Error");
    } finally {
      resetRequestState();
    }
  }

  /**
   * Start New Conversation
   */
  function resetConversation() {
    if (window.speechSynthesis) {
      window.speechSynthesis.cancel();
    }
    if (recognition && isListening) {
      try {
        recognition.stop();
      } catch (_) {}
    }

    currentThreadId = null;
    sessionStorage.removeItem(STORAGE_KEY_THREAD);
    chatTranscript.textContent = "";
    messageInput.value = "";
    voiceInterim.textContent = "";
    clearMicrophonePermissionWarning();
    setLoading(false);

    // Append default greeting
    appendMessage(
      "Receptionist",
      "Hello! Welcome to our appointment service. How can I help you discover our services, check staff availability, or assist with your appointment needs today?"
    );
    setStatus("ready", "Ready");
  }

  // Initialize Speech Recognition
  recognition = initSpeechRecognition();

  // Event Listeners
  btnStartSpeaking.addEventListener("click", function () {
    if (recognition && !isListening) {
      try {
        recognition.start();
      } catch (e) {
        console.warn("Recognition already started or errored:", e);
      }
    }
  });

  btnStopListening.addEventListener("click", function () {
    if (recognition && isListening) {
      try {
        recognition.stop();
      } catch (_) {}
    }
  });

  btnMute.addEventListener("click", function () {
    isMuted = !isMuted;
    if (isMuted) {
      if (window.speechSynthesis) {
        window.speechSynthesis.cancel();
      }
      muteLabel.textContent = "Muted";
      btnMute.classList.add("btn-outline");
      btnMute.classList.remove("btn-secondary");
    } else {
      muteLabel.textContent = "Audio On";
      btnMute.classList.add("btn-secondary");
      btnMute.classList.remove("btn-outline");
    }
  });

  btnNewChat.addEventListener("click", function () {
    resetConversation();
  });

  chatForm.addEventListener("submit", function (e) {
    e.preventDefault();
    sendMessage(messageInput.value);
  });

  // Handle Enter keypress in text input
  messageInput.addEventListener("keydown", function (e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage(messageInput.value);
    }
  });
})();
