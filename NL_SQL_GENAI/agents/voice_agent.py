from dataclasses import dataclass
import hashlib
import importlib
import json
import os
import tempfile

import requests


DEFAULT_MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MB


@dataclass
class VoiceConfig:
    """Configuration for speech-to-text limits, timeouts, and voice output."""

    max_audio_bytes: int = DEFAULT_MAX_AUDIO_BYTES
    stt_timeout_seconds: float = 20.0
    language: str = "en"
    tts_rate: float = 1.0
    tts_pitch: float = 1.0


@dataclass
class VoiceTranscriptionResult:
    """Structured output of speech-to-text transcription."""

    status: str  # ok | empty | error
    text: str = ""
    engine: str = ""
    audio_hash: str = ""
    error_message: str = ""

    def to_dict(self):
        return {
            "status": self.status,
            "text": self.text,
            "engine": self.engine,
            "audio_hash": self.audio_hash,
            "error_message": self.error_message,
        }


def compute_audio_fingerprint(audio_bytes):
    """Return a short SHA-256 digest for deduplicating reruns without storing audio."""
    if not audio_bytes:
        return ""
    return hashlib.sha256(audio_bytes).hexdigest()[:16]


def _transcribe_with_faster_whisper(model, audio_path, language):
    """Transcribe with a compatibility shim for newer PyAV Windows wheels."""
    import av

    original_open = av.open

    def compatible_open(*args, **kwargs):
        kwargs.pop("metadata_errors", None)
        return original_open(*args, **kwargs)

    av.open = compatible_open
    try:
        return model.transcribe(audio_path, language=language)
    finally:
        av.open = original_open


def build_browser_tts_html(text, rate=1.0, pitch=1.0):
    """Build a safe, self-contained HTML snippet using Web Speech API speechSynthesis."""
    clean = " ".join(str(text or "").split()).strip()
    if not clean:
        return ""
    # Bound spoken length so long tables aren't read verbatim
    if len(clean) > 600:
        clean = clean[:597].rstrip() + "..."
    payload = json.dumps(clean)
    return f"""
    <script>
    (function() {{
        try {{
            if (typeof window !== "undefined" && "speechSynthesis" in window) {{
                window.speechSynthesis.cancel();
                var utter = new SpeechSynthesisUtterance({payload});
                utter.rate = {float(rate):.2f};
                utter.pitch = {float(pitch):.2f};
                window.speechSynthesis.speak(utter);
            }}
        }} catch (e) {{
            // Ignore browser TTS permission/autoplay blocks gracefully
        }}
    }})();
    </script>
    """


class VoiceInteractionAgent:
    """Handles transient speech-to-text transcription and optional text-to-speech output."""

    name = "VoiceInteractionAgent"

    def __init__(self, stt_callable=None):
        """Optionally accept a custom `stt_callable(audio_bytes, mime_type, config) -> str`."""
        self.stt_callable = stt_callable

    def transcribe(
        self,
        audio_bytes,
        mime_type="audio/wav",
        stt_config=None,
        config=None,
    ):
        """Transcribe in-memory audio bytes to text without persisting audio files."""
        cfg = config or VoiceConfig()
        if not audio_bytes:
            return VoiceTranscriptionResult(
                status="empty",
                error_message="No audio was captured. Please check your microphone and try again.",
            )

        if len(audio_bytes) > cfg.max_audio_bytes:
            return VoiceTranscriptionResult(
                status="error",
                error_message=(
                    f"Audio recording exceeds the {cfg.max_audio_bytes // (1024 * 1024)} MB limit. "
                    "Please record a shorter question."
                ),
            )

        audio_hash = compute_audio_fingerprint(audio_bytes)

        # 1. Custom / injected STT engine (e.g. local test or app-provided backend)
        if self.stt_callable is not None:
            try:
                transcript = (self.stt_callable(audio_bytes, mime_type, cfg) or "").strip()
                if not transcript:
                    return VoiceTranscriptionResult(
                        status="empty",
                        engine="custom_stt",
                        audio_hash=audio_hash,
                        error_message="Could not recognize speech from the recording. Please try again or type your question.",
                    )
                return VoiceTranscriptionResult(
                    status="ok",
                    text=transcript,
                    engine="custom_stt",
                    audio_hash=audio_hash,
                )
            except Exception as exc:
                return VoiceTranscriptionResult(
                    status="error",
                    engine="custom_stt",
                    audio_hash=audio_hash,
                    error_message=f"Speech recognition failed: {exc}",
                )

        # 2. OpenAI-compatible Whisper API (if STT_API_KEY or OPENAI_API_KEY is configured)
        stt_cfg = stt_config or {}
        api_key = (
            stt_cfg.get("api_key")
            or os.environ.get("STT_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip()
        if api_key:
            endpoint = (
                stt_cfg.get("endpoint")
                or os.environ.get("STT_API_URL")
                or "https://api.openai.com/v1/audio/transcriptions"
            )
            model = stt_cfg.get("model") or os.environ.get("STT_MODEL") or "whisper-1"
            ext = "wav" if "wav" in (mime_type or "").lower() else "webm"
            try:
                resp = requests.post(
                    endpoint,
                    headers={"Authorization": f"Bearer {api_key}"},
                    files={"file": (f"voice_query.{ext}", audio_bytes, mime_type or "audio/wav")},
                    data={"model": model, "language": cfg.language},
                    timeout=cfg.stt_timeout_seconds,
                )
                resp.raise_for_status()
                transcript = (resp.json().get("text") or "").strip()
                if not transcript:
                    return VoiceTranscriptionResult(
                        status="empty",
                        engine="whisper_api",
                        audio_hash=audio_hash,
                        error_message="Speech recognition returned an empty transcript. Please try speaking clearly or edit manually.",
                    )
                return VoiceTranscriptionResult(
                    status="ok",
                    text=transcript,
                    engine="whisper_api",
                    audio_hash=audio_hash,
                )
            except Exception as exc:
                return VoiceTranscriptionResult(
                    status="error",
                    engine="whisper_api",
                    audio_hash=audio_hash,
                    error_message=f"Speech-to-text API error: {exc}",
                )

        # 3. Local faster-whisper or SpeechRecognition (if installed) with immediate temp cleanup
        if importlib.util.find_spec("faster_whisper") is not None:
            tmp_path = None
            try:
                from faster_whisper import WhisperModel

                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
                tmp_path = tmp.name
                tmp.write(audio_bytes)
                tmp.close()

                model = WhisperModel("base", device="cpu", compute_type="int8")
                segments, _ = _transcribe_with_faster_whisper(
                    model,
                    tmp_path,
                    cfg.language,
                )
                transcript = " ".join(seg.text.strip() for seg in segments).strip()
                if not transcript:
                    return VoiceTranscriptionResult(
                        status="empty",
                        engine="faster_whisper",
                        audio_hash=audio_hash,
                        error_message="No speech detected in the recording.",
                    )
                return VoiceTranscriptionResult(
                    status="ok",
                    text=transcript,
                    engine="faster_whisper",
                    audio_hash=audio_hash,
                )
            except Exception as exc:
                return VoiceTranscriptionResult(
                    status="error",
                    engine="faster_whisper",
                    audio_hash=audio_hash,
                    error_message=f"Local speech recognition failed: {exc}",
                )
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.unlink(tmp_path)

        return VoiceTranscriptionResult(
            status="error",
            audio_hash=audio_hash,
            error_message=(
                "No speech-to-text engine is configured. Set `STT_API_KEY` / `OPENAI_API_KEY` "
                "(or install `faster-whisper`) to transcribe microphone audio, or type/edit your question directly."
            ),
        )
