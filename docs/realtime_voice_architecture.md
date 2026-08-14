# Realtime Web Voice Architecture — Phase 1

Date: 2026-08-13

This phase adds the backend architecture and session foundation for realtime
web voice. It does not replace the current browser voice demo yet.

## Current Browser Voice

```text
Browser microphone
        ↓
SpeechRecognition / webkitSpeechRecognition
        ↓
Transcript review
        ↓
Explicit Send
        ↓
POST /agent/message
        ↓
ConversationAgentService
        ↓
LangGraph + appointment services
        ↓
Assistant text
        ↓
speechSynthesis
```

Current behavior intentionally remains available as a fallback:

- browser `SpeechRecognition` or `webkitSpeechRecognition`
- transcript buffer and review before send
- explicit Send button
- existing `/agent/message` endpoint
- `sessionStorage` thread reuse
- `speechSynthesis` output
- Web Call UI remains a browser demo
- Phone Call remains a future channel

## Target Realtime Architecture

```text
Browser / Phone
        ↓
RealtimeTransportAdapter
        ↓
VoiceSessionService
        ↓
VAD / STT / Turn Detection
        ↓
ConversationAgentService
        ↓
LangGraph
        ↓
business services
        ↓
TTS
        ↓
RealtimeTransportAdapter
```

The appointment assistant still has one intelligence and business authority:

```text
ConversationAgentService
        ↓
LangGraph
        ↓
booking / cancellation / rescheduling / reminders / PostgreSQL
```

The voice layer is transport and speech infrastructure only.

## Session Identity

Do not confuse these IDs:

| ID | Meaning |
|---|---|
| `voice_session_id` | realtime transport/session identity |
| `thread_id` | existing appointment conversation thread |
| `conversation_id` | database conversation row |

Mapping:

```text
voice_session_id
        ↓
thread_id
        ↓
ConversationAgentService
        ↓
LangGraph checkpoint / persisted AI messages
```

Chat and voice can share the same appointment conversation by using the same
`thread_id`.

## Voice Session States

The first phase defines explicit, testable states:

```text
IDLE
LISTENING
TRANSCRIBING
THINKING
SPEAKING
INTERRUPTED
ENDED
ERROR
```

Invalid state transitions produce controlled `session.error` events.

## Audio Contract

Provider-specific audio formats must not leak into business logic.

The internal contract is:

- `AudioFormat`
  - `sample_rate`
  - `channels`
  - `encoding`
- `AudioFrame`
  - `payload`
  - `format`
  - `sequence`
  - optional `timestamp_ms`

Future providers may normalize/resample audio behind adapters.

## Provider Abstractions

Phase 1 defines provider-swappable boundaries:

- `RealtimeTransportAdapter`
- `VoiceActivityDetector`
- `SpeechToTextAdapter`
- `TextToSpeechAdapter`
- `TurnDetectionAdapter`

Business logic must not import Silero, Whisper, Parakeet, Qwen, Kokoro, Twilio,
SIP, WebRTC, or browser-specific audio APIs directly.

## Generation-Aware Cancellation

Each assistant response generation has a `generation_id`.

When interruption happens:

```text
active generation
        ↓
response.cancelled
        ↓
generation_id changes
        ↓
late text/audio from old generation is ignored
```

This is required for future real barge-in. It does not rely only on browser
`speechSynthesis.cancel()`.

## Realtime Event Contract

The first WebSocket foundation uses a small event vocabulary:

| Event | Direction | Purpose |
|---|---|---|
| `session.created` | server → client | voice session created |
| `session.updated` | server → client | lifecycle state changed |
| `input_audio.started` | server → client | input listening started |
| `input_audio.stopped` | server → client | input moved to transcription |
| `transcript.partial` | server → client | partial STT text |
| `transcript.final` | client/server | final transcript text |
| `response.created` | server → client | assistant generation started |
| `response.text.delta` | server → client | future streaming text chunk |
| `response.text.done` | server → client | assistant final text |
| `response.audio.delta` | server → client | future streaming audio chunk |
| `response.audio.done` | server → client | future audio completion |
| `response.cancelled` | server → client | generation cancelled |
| `session.error` | server → client | safe error |
| `session.ended` | server → client | session closed |

## WebSocket Foundation

Endpoint:

```text
/voice/realtime
```

Current accepted JSON control events:

```json
{"type": "session.create", "thread_id": "optional-existing-thread-uuid"}
{"type": "input_audio.start", "voice_session_id": "..."}
{"type": "input_audio.stop", "voice_session_id": "..."}
{"type": "transcript.final", "voice_session_id": "...", "text": "hello"}
{"type": "response.cancel", "voice_session_id": "..."}
{"type": "session.close", "voice_session_id": "..."}
```

The route does not contain booking, cancellation, rescheduling, or reminder
logic. It delegates final transcript text to `VoiceSessionService`, which then
delegates to `ConversationAgentService`.

## Security Boundary

The development WebSocket follows current local demo conventions. Before
production use, the endpoint must add:

- authentication
- tenant authorization
- session ownership checks
- origin validation
- rate limiting
- audio size limits
- max session duration
- abuse monitoring

No secrets are exposed in realtime events.

## Provider Implementation Strategy

Do not copy the Hugging Face spike repository into this project.

Do not add heavy Torch/model dependencies in this phase.

Later providers should attach through adapters such as:

```text
HFRealtimeSpeechAdapter
FasterWhisperSpeechToTextAdapter
QwenTextToSpeechAdapter
KokoroTextToSpeechAdapter
TwilioTransportAdapter
WebRTCTransportAdapter
```

## D: Speech Cache Strategy

Future speech model work should avoid filling `C:`.

Recommended later cache paths:

```text
D:\techorin-ai-cache\huggingface
D:\techorin-ai-cache\temp
```

Future environment variables may include:

```text
HF_HOME=D:\techorin-ai-cache\huggingface
TRANSFORMERS_CACHE=D:\techorin-ai-cache\huggingface
TORCH_HOME=D:\techorin-ai-cache\torch
TMP=D:\techorin-ai-cache\temp
TEMP=D:\techorin-ai-cache\temp
```

## Actual Speech Pipeline — Realtime Web Call Phase

Date: 2026-08-13

The realtime Web Call now has a first server-backed speech path:

```text
Browser microphone
        ↓
navigator.mediaDevices.getUserMedia
        ↓
Web Audio capture
        ↓
PCM16 mono 16 kHz binary WebSocket frames
        ↓
/voice/realtime
        ↓
Silero VAD
        ↓
faster-whisper small.en CPU INT8
        ↓
VoiceSessionService
        ↓
ConversationAgentService
        ↓
LangGraph + appointment business services
        ↓
assistant text
        ↓
Pocket TTS
        ↓
response.audio.delta events
        ↓
browser Web Audio playback
```

There is still only one appointment brain:

```text
ConversationAgentService
        ↓
LangGraph
        ↓
booking / cancellation / rescheduling / reminders / PostgreSQL
```

The speech layer does not duplicate booking, cancellation, rescheduling,
availability, reminders, HITL, tenant, or model-selection logic.

### Implemented provider adapters

- `SileroVoiceActivityDetector`
  - package: `silero-vad`
  - ONNX load path: `load_silero_vad(onnx=True)`
  - target input: PCM16 mono 16 kHz
  - default threshold: `0.5`
  - per-session buffer/state
- `FasterWhisperSpeechToText`
  - package: `faster-whisper`
  - model: `small.en`
  - device: `cpu`
  - compute type: `int8`
  - CPU threads: conservative half-core cap, max 4
  - model cache/download root: D: Hugging Face cache
- `PocketTextToSpeech`
  - package: `pocket-tts`
  - voice: built-in `alba`
  - output: PCM audio chunks sent as `response.audio.delta`

`small.en` was selected instead of `tiny` because the assistant must understand
appointment requests reliably enough for a TL demo. It was selected instead of
medium/large because this is a realtime call path where CPU latency, memory,
and disk use matter.

Provider imports remain outside business services. Normal `/agent/message`
chat does not call STT or TTS.

### Realtime event additions

The WebSocket now supports JSON controls plus binary PCM frames.

Binary client frames must be:

```text
PCM16
mono
16 kHz
little-endian
```

Additional event meanings:

| Event | Direction | Purpose |
|---|---|---|
| `speech_started` | server → client | Silero detected user speech |
| `speech_stopped` | server → client | Silero detected end of user speech |
| `response.audio.delta` | server → client | base64 PCM assistant audio chunk |
| `response.audio.done` | server → client | server TTS audio complete |

Malformed binary frames return `session.error`.

### Local D: cache strategy

Speech model work must avoid filling `C:`.

Local development cache paths:

```text
D:\techorin-ai-cache\huggingface
D:\techorin-ai-cache\huggingface\hub
D:\techorin-ai-cache\temp
D:\techorin-ai-cache\pip
```

Local process environment variables:

```text
HF_HOME=D:\techorin-ai-cache\huggingface
HF_HUB_CACHE=D:\techorin-ai-cache\huggingface\hub
TMP=D:\techorin-ai-cache\temp
TEMP=D:\techorin-ai-cache\temp
PIP_CACHE_DIR=D:\techorin-ai-cache\pip
```

Do not commit model files, generated WAV files, or cache folders.

### Known-audio proof

Known generated WAV:

```text
D:\techorin-ai-cache\temp\known_booking_phrase.wav
```

Expected phrase:

```text
I want to book an appointment tomorrow afternoon.
```

Observed on 2026-08-13:

| Measurement | Result |
|---|---:|
| audio duration | 2.32 s |
| Silero speech detected | yes |
| Silero timestamps | 0.0 s → 2.3 s |
| Silero detection time | 0.326 s |
| faster-whisper transcript | `I want to book an appointment tomorrow afternoon.` |
| STT inference time | 57.20 s |
| STT real-time factor | 24.66 |

The STT result was semantically exact. The latency includes first-run
download/model-load cost and is not yet an optimized warm-session benchmark.

### Pocket TTS proof

Phrase:

```text
Hello. How can I help with your appointment today?
```

Observed on 2026-08-13:

| Measurement | Result |
|---|---:|
| frames | 33 |
| samples | 63,360 |
| sample rate | 24,000 Hz |
| channels | 1 |
| audio duration | 2.64 s |
| first audio / generation time | 4.94 s |
| total generation time | 4.94 s |

The proof verifies valid non-empty audio and metadata. Human audible quality is
manual-deferred.

### Browser Web Call vs Browser Voice fallback

There are now two separate browser voice paths:

| Path | Input | STT | Output |
|---|---|---|---|
| Real Web Call | `getUserMedia` + Web Audio PCM | server faster-whisper | server Pocket TTS audio |
| Browser Voice fallback | `SpeechRecognition` / `webkitSpeechRecognition` | browser/provider | browser `speechSynthesis` |

The fallback is intentionally preserved for browsers/environments where the
real Web Call cannot start.

Phone Call remains Coming Soon. No telephony is implemented.

### Manual smoke test status

Automated proof is complete for:

- binary PCM WebSocket acceptance
- VAD/STT/TTS adapter boundaries
- transcript handoff into the same `ConversationAgentService`
- server audio event emission
- browser real Web Call code path
- stale audio suppression by generation ID
- fallback preservation

Manual-deferred:

- actual human microphone speech in Edge
- subjective microphone capture quality
- subjective Pocket TTS listening quality
- human-feel barge-in timing

### Next stages

Immediate next phase after human smoke test:

```text
Warm-session latency hardening
        ↓
AudioWorklet file-based capture path
        ↓
WebRTC transport
        ↓
approved telephone provider adapter
```

Do not start WebRTC or telephony until the Web Call smoke test is accepted.

## Realtime Latency — Phase 2B Warm Session

Date: 2026-08-13

Phase 2B separates cold startup from normal warm conversation latency.

### Provider lifecycle

- Normal chat and `/agent/message` do not load speech models.
- First real Web Call session prepares the speech stack once.
- `FasterWhisperSpeechToText` caches the `small.en` model per process/config.
- `PocketTextToSpeech` caches the Pocket TTS model and `alba` voice state per process.
- Silero VAD keeps mutable speech state per voice session.
- Blocking STT/TTS work is run behind the WebSocket route through a worker-thread boundary.

### Storage

Current local paths remain on D:

```text
HF_HOME=D:\techorin-ai-cache\huggingface
HF_HUB_CACHE=D:\techorin-ai-cache\huggingface\hub
TEMP=D:\techorin-ai-cache\temp
TMP=D:\techorin-ai-cache\temp
```

Measured free space:

| Drive | Free |
|---|---:|
| C: | 10.0 GB |
| D: | 222.43 GB |

C: increased mainly because the project-local `.venv` grew to about 1.11 GB
after installing CPU PyTorch and speech dependencies. Hugging Face models and
generated audio remained on D:.

### STT warm measurements

Known phrase:

```text
I want to book an appointment tomorrow afternoon.
```

Audio duration: 2.32 s.

| Measurement | Seconds | RTF |
|---|---:|---:|
| model load / construction | 3.18 | n/a |
| transcription run 1 | 1.19 | 0.51 |
| transcription run 2 | 1.21 | 0.52 |
| transcription run 3 | 1.23 | 0.53 |

Representative warm STT latency: about 1.21 s.

Decision: keep `small.en`. Warm performance is acceptable enough for a human
smoke test and gives better reliability than tiny models.

### TTS warm measurements

Phrase:

```text
Hello. How can I help with your appointment today?
```

Pocket TTS now uses `generate_audio_stream()` internally.

| Measurement | First audio | Total |
|---|---:|---:|
| model/voice init | n/a | 1.72 s |
| generation run 1 | 0.10 s | 0.70 s |
| generation run 2 | 0.08 s | 0.62 s |
| generation run 3 | 0.08 s | 0.65 s |

Representative warm TTS first-audio latency: about 0.08–0.10 s.

### Known-audio end-to-end proof

Observed with cached models:

| Stage | Result |
|---|---:|
| Silero VAD detected speech | yes |
| Silero detection time | 1.55 s |
| faster-whisper transcript | `I want to book an appointment tomorrow afternoon.` |
| STT time | 1.28 s |
| same agent boundary called | yes |
| agent boundary time with fake test agent | < 0.01 s |
| TTS total wall time | 0.70 s |
| TTS first-audio payload metadata | 0.10 s |
| audio delta events | 30 |
| audio done event | yes |

For a real Gemini-backed turn, total speech-stop to first audio is estimated as:

```text
STT warm latency
        +
ConversationAgentService / Gemini latency
        +
Pocket TTS first-audio latency
```

Using the measured speech components only:

```text
~1.2 s STT + agent latency + ~0.1 s TTS first audio
```

The remaining variable is live agent/model latency for the specific appointment
workflow turn.

### Manual smoke-test procedure

Manual status remains `MANUAL DEFERRED` until the user tests it.

Procedure:

1. Start FastAPI.
2. Open the browser demo.
3. Choose Web Call.
4. Allow microphone permission.
5. Say: `I want to book an appointment tomorrow afternoon.`
6. Confirm the transcript appears in the conversation.
7. Confirm server-generated assistant audio plays.
8. Continue one booking turn.
9. Interrupt the assistant while it is speaking.
10. Confirm old audio stops and the new user turn is accepted.

Do not mark microphone, listening quality, or barge-in feel as passed until the
human user performs this test.

## Phase 3 — WebRTC Transport and Telephony-Ready Boundary

Date: 2026-08-14

Phase 3 adds WebRTC as a realtime browser media transport while preserving the
existing WebSocket Web Call path as a debug/fallback transport.

The intelligence path remains unchanged:

```text
Browser
   ├── WebSocket /voice/realtime
   └── WebRTC /voice/webrtc/offer
              ↓
      RealtimeTransportAdapter
              ↓
      VoiceSessionService
              ↓
      Silero VAD / faster-whisper / Pocket TTS
              ↓
      ConversationAgentService
              ↓
      LangGraph + appointment services
```

Future telephony uses the same shape:

```text
Phone / PSTN / SIP
        ↓
TelephonyAdapter
        ↓
same VoiceSessionService
        ↓
same ConversationAgentService
        ↓
same appointment backend
```

### WebSocket role

`/voice/realtime` remains available for:

- local debugging
- automated integration tests
- fallback when WebRTC is unavailable
- controlled PCM16 frame testing

It still accepts:

- JSON lifecycle/control events
- binary PCM16 mono 16 kHz frames

### WebRTC role

`POST /voice/webrtc/offer` is the simple demo signaling endpoint.

The browser sends:

- SDP offer
- optional existing `thread_id`

The server returns:

- SDP answer
- `voice_session_id`
- `transport_connection_id`
- attached `thread_id`
- browser ICE server configuration

The browser Web Call button now prefers WebRTC when `RTCPeerConnection` is
available. The WebSocket path can still be forced for debugging with:

```text
?voiceTransport=websocket
```

### Audio formats

WebRTC RTP/media formats stay inside the WebRTC adapter.

Incoming WebRTC audio is normalized to:

```text
PCM16
mono
16 kHz
AudioFrame
```

before it reaches `VoiceSessionService`.

Pocket TTS output remains internal PCM frames and is paced through an outgoing
WebRTC audio track instead of leaking provider-specific audio into the browser
control path.

### Control and lifecycle

WebRTC uses a data channel for the same lifecycle vocabulary:

- `session.created`
- `session.updated`
- `speech_started`
- `speech_stopped`
- `transcript.final`
- `response.created`
- `response.text.done`
- `response.audio.delta`
- `response.audio.done`
- `response.cancelled`
- `session.error`
- `session.ended`

The data channel carries events only. Appointment logic is not duplicated in
the transport.

### Cancellation and stale audio

`VoiceSessionService` remains the authority for `generation_id`.

When barge-in/interruption happens:

```text
speech_started
        ↓
cancel active generation
        ↓
response.cancelled
        ↓
drop stale queued audio
        ↓
continue the new user turn
```

No WebRTC-specific appointment or LangGraph logic exists.

### Session identity

The transport layer now distinguishes:

| ID | Meaning |
|---|---|
| `transport_connection_id` | one WebRTC/WebSocket/future call transport connection |
| `voice_session_id` | one voice session managed by `VoiceSessionService` |
| `thread_id` | the existing appointment conversation thread |

Future telephone metadata can attach:

- provider call ID
- caller number
- called number

No database table was added in Phase 3 because current persistence is not
required for transport metadata.

### ICE / STUN / TURN readiness

Localhost can use direct host ICE candidates.

Future deployment can configure:

```text
WEBRTC_ICE_URLS=stun:example.com:3478,turn:example.com:3478
WEBRTC_TURN_USERNAME=...
WEBRTC_TURN_PASSWORD=...
```

No TURN credentials are hardcoded.

### Manual status

Human live microphone quality, audible TTS quality, and barge-in feel remain:

```text
MANUAL DEFERRED
```

They must be tested by a human in the browser before being marked passed.
