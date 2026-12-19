import os
import time
import threading
import numpy as np
import resampy

from utils.logger import logger
from .base_tts import BaseTTS, State
from registry import register

try:
    from piper_tts import PiperVoice
except ImportError:
    from piper import PiperVoice


DEFAULT_PIPER_MODEL = "models/piper/vi_VN-vais1000-medium.onnx"

_VOICE_CACHE = {}
_VOICE_LOCK = threading.Lock()


def _resolve_model_path(ref_file: str) -> str:
    """Resolve a voice model path from REF_FILE (accepts direct .onnx path or voice name under models/piper)."""
    ref = (ref_file or "").strip()
    if ref:
        if os.path.isfile(ref):
            return ref
        candidate = os.path.join("models", "piper", ref if ref.endswith(".onnx") else f"{ref}.onnx")
        if os.path.isfile(candidate):
            return candidate
    if os.path.isfile(DEFAULT_PIPER_MODEL):
        return DEFAULT_PIPER_MODEL
    raise FileNotFoundError(
        f"Piper ONNX voice model not found (tried '{ref}' and '{DEFAULT_PIPER_MODEL}'). "
        "Download one with: python -m piper.download_voices vi_VN-vais1000-medium --data-dir models/piper"
    )


def _get_voice(model_path: str) -> PiperVoice:
    with _VOICE_LOCK:
        voice = _VOICE_CACHE.get(model_path)
        if voice is None:
            t0 = time.perf_counter()
            voice = PiperVoice.load(model_path)
            _VOICE_CACHE[model_path] = voice
            logger.info(f"Loaded Piper voice model: {model_path} ({time.perf_counter() - t0:.2f}s)")
        return voice


@register("tts", "pipertts")
class PiperTTS(BaseTTS):
    def __init__(self, opt, parent):
        super().__init__(opt, parent)
        # Preload default voice on startup so the first utterance has zero load latency
        try:
            model_path = _resolve_model_path(getattr(self.opt, "REF_FILE", ""))
            _get_voice(model_path)
        except Exception as e:
            logger.warning(f"PiperTTS preload warning: {e}")

    def txt_to_audio(self, msg: tuple[str, dict]):
        text, textevent = msg
        text = (text or "").strip()
        if not text:
            return

        ref_file = textevent.get("tts", {}).get("ref_file") or getattr(self.opt, "REF_FILE", "")
        t = time.perf_counter()
        try:
            model_path = _resolve_model_path(ref_file)
            voice = _get_voice(model_path)

            audio_chunks = []
            sample_rate = None
            for chunk in voice.synthesize(text):
                if self.state != State.RUNNING:
                    return
                if hasattr(chunk, "audio_float_array"):
                    arr = np.asarray(chunk.audio_float_array, dtype=np.float32)
                else:
                    arr = np.frombuffer(chunk.audio_int16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                if sample_rate is None:
                    sample_rate = getattr(chunk, "sample_rate", voice.config.sample_rate)
                if arr.size > 0:
                    audio_chunks.append(arr)

            logger.info(f"-------piper tts time:{time.perf_counter() - t:.4f}s")
            if not audio_chunks:
                logger.warning(f"PiperTTS produced empty audio for text: {text}")
                return

            stream = np.concatenate(audio_chunks).astype(np.float32)
            if stream.ndim > 1:
                stream = stream[:, 0]

            if sample_rate and sample_rate != self.sample_rate and stream.shape[0] > 0:
                stream = resampy.resample(x=stream, sr_orig=sample_rate, sr_new=self.sample_rate).astype(np.float32)

            streamlen = stream.shape[0]
            idx = 0
            while streamlen >= self.chunk and self.state == State.RUNNING:
                eventpoint = {}
                streamlen -= self.chunk
                if idx == 0:
                    eventpoint = {"status": "start", "text": text}
                elif streamlen < self.chunk:
                    eventpoint = {"status": "end", "text": text}
                eventpoint.update(**textevent)
                self.parent.put_audio_frame(stream[idx:idx + self.chunk], eventpoint)
                idx += self.chunk
        except Exception:
            logger.exception("pipertts")

