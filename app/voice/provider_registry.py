"""Primary/fallback STT and TTS provider selection for the realtime voice pipeline."""

from __future__ import annotations

import logging

from app.core.config import Settings
from app.voice.contracts import SpeechRecognitionResult, SpeechSynthesisResult
from app.voice.providers import (
    FasterWhisperSpeechToText,
    KokoroTextToSpeech,
    MoonshineSpeechToText,
    PocketTextToSpeech,
)

logger = logging.getLogger(__name__)

STT_PROVIDER_LABELS = {"moonshine": "Moonshine", "faster_whisper": "Faster-Whisper"}
TTS_PROVIDER_LABELS = {"kokoro": "Kokoro", "pocket_tts": "PocketTTS"}


class FallbackSpeechToText:
    """Runtime primary/fallback STT wrapper that reports the active provider truthfully."""

    def __init__(
        self,
        *,
        primary_name: str,
        primary: object,
        fallback_name: str | None = None,
        fallback: object | None = None,
    ) -> None:
        self._primary_name = primary_name
        self._primary = primary
        self._fallback_name = fallback_name
        self._fallback = fallback
        self._primary_broken = False
        self.active_provider_name = primary_name
        self.last_failure: str | None = None

    def transcribe(self, audio: bytes, *, sample_rate: int) -> SpeechRecognitionResult:
        if not self._primary_broken:
            try:
                result = self._primary.transcribe(audio, sample_rate=sample_rate)
                self.active_provider_name = self._primary_name
                return result
            except Exception as exc:  # noqa: BLE001 - deliberately broad: any provider failure falls back
                self._primary_broken = True
                self.last_failure = f"{self._primary_name} STT failed: {type(exc).__name__}: {exc}"
                logger.warning(
                    "stt_primary_provider_failed",
                    extra={"provider": self._primary_name, "error": str(exc)},
                )
        if self._fallback is None:
            raise RuntimeError(self.last_failure or "STT provider is unavailable and no fallback is configured.")
        self.active_provider_name = self._fallback_name or "fallback"
        return self._fallback.transcribe(audio, sample_rate=sample_rate)

    def _model(self) -> object:
        """Warm the active provider once so the first turn doesn't pay model-load cost."""

        if not self._primary_broken:
            try:
                loaded = self._primary._model() if hasattr(self._primary, "_model") else self._primary
                self.active_provider_name = self._primary_name
                return loaded
            except Exception as exc:  # noqa: BLE001
                self._primary_broken = True
                self.last_failure = f"{self._primary_name} STT failed to load: {type(exc).__name__}: {exc}"
                logger.warning(
                    "stt_primary_provider_failed",
                    extra={"provider": self._primary_name, "error": str(exc)},
                )
        if self._fallback is None:
            raise RuntimeError(self.last_failure or "STT provider is unavailable and no fallback is configured.")
        self.active_provider_name = self._fallback_name or "fallback"
        return self._fallback._model() if hasattr(self._fallback, "_model") else self._fallback

    def transcribe_partial(self, audio: bytes, *, sample_rate: int) -> str:
        source = self._primary if not self._primary_broken else self._fallback
        if source is None or not hasattr(source, "transcribe_partial"):
            return ""
        try:
            return source.transcribe_partial(audio, sample_rate=sample_rate)
        except Exception:  # noqa: BLE001 - partial preview is best-effort only
            return ""

    def close(self) -> None:
        for provider in (self._primary, self._fallback):
            if provider is None:
                continue
            try:
                provider.close()
            except Exception:  # noqa: BLE001
                pass

    def status(self) -> dict[str, str | None]:
        return {
            "primary": self._primary_name,
            "fallback": self._fallback_name,
            "active": self.active_provider_name,
            "degraded": self._primary_broken,
            "last_failure": self.last_failure,
        }


class FallbackTextToSpeech:
    """Runtime primary/fallback TTS wrapper that reports the active provider truthfully."""

    def __init__(
        self,
        *,
        primary_name: str,
        primary: object,
        fallback_name: str | None = None,
        fallback: object | None = None,
    ) -> None:
        self._primary_name = primary_name
        self._primary = primary
        self._fallback_name = fallback_name
        self._fallback = fallback
        self._primary_broken = False
        self.active_provider_name = primary_name
        self.last_failure: str | None = None

    def _load(self) -> None:
        """Warm the active provider once so the first turn doesn't pay model-load cost."""

        if not self._primary_broken and hasattr(self._primary, "_load"):
            try:
                self._primary._load()
                self.active_provider_name = self._primary_name
                return
            except Exception as exc:  # noqa: BLE001
                self._primary_broken = True
                self.last_failure = f"{self._primary_name} TTS failed to load: {type(exc).__name__}: {exc}"
                logger.warning(
                    "tts_primary_provider_failed",
                    extra={"provider": self._primary_name, "error": str(exc)},
                )
        if self._fallback is not None and hasattr(self._fallback, "_load"):
            self._fallback._load()
            self.active_provider_name = self._fallback_name or "fallback"

    def synthesize(
        self,
        text: str,
        *,
        voice_session_id: str,
        generation_id: int,
    ) -> SpeechSynthesisResult:
        if not self._primary_broken:
            try:
                result = self._primary.synthesize(
                    text, voice_session_id=voice_session_id, generation_id=generation_id
                )
                self.active_provider_name = self._primary_name
                return result
            except Exception as exc:  # noqa: BLE001
                self._primary_broken = True
                self.last_failure = f"{self._primary_name} TTS failed: {type(exc).__name__}: {exc}"
                logger.warning(
                    "tts_primary_provider_failed",
                    extra={"provider": self._primary_name, "error": str(exc)},
                )
        if self._fallback is None:
            raise RuntimeError(self.last_failure or "TTS provider is unavailable and no fallback is configured.")
        self.active_provider_name = self._fallback_name or "fallback"
        return self._fallback.synthesize(
            text, voice_session_id=voice_session_id, generation_id=generation_id
        )

    def cancel(self, *, voice_session_id: str, generation_id: int) -> None:
        # Cancel on both providers unconditionally: cheap and guarantees the
        # generation is stopped regardless of which one produced it.
        for provider in (self._primary, self._fallback):
            if provider is None:
                continue
            try:
                provider.cancel(voice_session_id=voice_session_id, generation_id=generation_id)
            except Exception:  # noqa: BLE001
                pass

    def status(self) -> dict[str, str | None]:
        return {
            "primary": self._primary_name,
            "fallback": self._fallback_name,
            "active": self.active_provider_name,
            "degraded": self._primary_broken,
            "last_failure": self.last_failure,
        }


def _build_stt(name: str) -> object:
    if name == "moonshine":
        return MoonshineSpeechToText()
    if name == "faster_whisper":
        return FasterWhisperSpeechToText()
    raise ValueError(f"Unknown STT provider '{name}'.")


def _build_tts(name: str) -> object:
    if name == "kokoro":
        return KokoroTextToSpeech()
    if name == "pocket_tts":
        return PocketTextToSpeech()
    raise ValueError(f"Unknown TTS provider '{name}'.")


def create_speech_to_text_adapter(settings: Settings) -> FallbackSpeechToText:
    """Build the primary/fallback STT adapter for browser Web Call."""

    primary = _build_stt(settings.stt_primary_provider)
    fallback_name: str | None = None
    fallback: object | None = None
    if (
        settings.stt_fallback_provider != "none"
        and settings.stt_fallback_provider != settings.stt_primary_provider
    ):
        fallback_name = settings.stt_fallback_provider
        fallback = _build_stt(settings.stt_fallback_provider)
    return FallbackSpeechToText(
        primary_name=settings.stt_primary_provider,
        primary=primary,
        fallback_name=fallback_name,
        fallback=fallback,
    )


def create_text_to_speech_adapter(settings: Settings) -> FallbackTextToSpeech:
    """Build the primary/fallback TTS adapter for browser Web Call."""

    primary = _build_tts(settings.tts_primary_provider)
    fallback_name: str | None = None
    fallback: object | None = None
    if (
        settings.tts_fallback_provider != "none"
        and settings.tts_fallback_provider != settings.tts_primary_provider
    ):
        fallback_name = settings.tts_fallback_provider
        fallback = _build_tts(settings.tts_fallback_provider)
    return FallbackTextToSpeech(
        primary_name=settings.tts_primary_provider,
        primary=primary,
        fallback_name=fallback_name,
        fallback=fallback,
    )


def create_legacy_speech_to_text_adapter() -> FasterWhisperSpeechToText:
    """Return the unmodified legacy STT adapter used for Twilio/PSTN calls."""

    return FasterWhisperSpeechToText()


def create_legacy_text_to_speech_adapter() -> PocketTextToSpeech:
    """Return the unmodified legacy TTS adapter used for Twilio/PSTN calls."""

    return PocketTextToSpeech()
