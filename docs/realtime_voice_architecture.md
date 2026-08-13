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
