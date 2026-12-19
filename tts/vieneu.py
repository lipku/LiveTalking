###############################################################################
#  VieNeu-TTS Streaming Plugin for LiveTalking
#  Connects to VieNeu-TTS OpenAI-compatible streaming API (apps.openai_speech)
#  using raw 16 kHz s16le PCM streaming for low-latency lip-sync.
###############################################################################

import hashlib
import os
import re
import threading
import time
from typing import Optional

import numpy as np
import requests

from registry import register
from utils.logger import logger
from .base_tts import BaseTTS, State


DEFAULT_SERVER_URL = "http://127.0.0.1:8020"
DEFAULT_MODEL = "vieneu-v3-turbo"
_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
_SAMPLING_KEYS = ("temperature", "top_k", "top_p", "repetition_penalty", "max_chars")

_ENROLLED_VOICES: dict[tuple[str, str], tuple[float, str]] = {}
_ENROLL_LOCK = threading.Lock()


def _safe_enrolled_name(file_path: str) -> str:
    """Build a deterministic voice ID matching VieNeu's _VOICE_NAME regex."""
    abs_path = os.path.abspath(file_path)
    stem = os.path.splitext(os.path.basename(abs_path))[0]
    cleaned = re.sub(r"[^0-9A-Za-z .\-]", "-", stem).strip(" .-_") or "clip"
    digest = hashlib.sha1(abs_path.encode("utf-8")).hexdigest()[:8]
    return f"ref-{cleaned[:45]}-{digest}"


@register("tts", "vieneutts")
@register("tts", "vieneu")
class VieNeuTTS(BaseTTS):
    """Streaming TTS plugin backed by a local/remote VieNeu-TTS speech server."""

    def __init__(self, opt, parent):
        super().__init__(opt, parent)
        raw_server = (
            getattr(self.opt, "TTS_SERVER", "")
            or os.environ.get("VIENEU_TTS_SERVER", "")
            or DEFAULT_SERVER_URL
        ).strip()
        self.server_url = raw_server.rstrip("/")
        self.api_key = os.environ.get("VIENEU_API_KEY", "").strip()
        self.model = os.environ.get("VIENEU_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
        self.connect_timeout = float(os.environ.get("VIENEU_CONNECT_TIMEOUT", "5"))
        self.read_timeout = float(os.environ.get("VIENEU_READ_TIMEOUT", "60"))

        self.session = requests.Session()
        self._resp_lock = threading.Lock()
        self._active_resp: Optional[requests.Response] = None
        self._warned_onnx_ref = False

        self._check_server_health()

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _check_server_health(self) -> None:
        try:
            r = self.session.get(
                f"{self.server_url}/health",
                headers=self._headers(),
                timeout=min(self.connect_timeout, 2.5),
            )
            if r.status_code == 200:
                info = r.json()
                logger.info(
                    f"VieNeuTTS connected: {self.server_url} "
                    f"(backend={info.get('backend')}, max_streams={info.get('max_streams')})"
                )
                ref = (getattr(self.opt, "REF_FILE", "") or "").strip()
                if ref and self._is_local_audio_file(ref):
                    self._ensure_enrolled(ref)
            else:
                logger.warning(
                    f"VieNeuTTS health check returned HTTP {r.status_code} at {self.server_url}: {r.text[:200]}"
                )
        except Exception as e:
            logger.warning(
                f"VieNeuTTS server not reachable at {self.server_url} ({e}). "
                f"Start it with start_vieneu_tts.bat / start_vieneu_tts.ps1 before speaking."
            )

    @staticmethod
    def _is_local_audio_file(spec: str) -> bool:
        ext = os.path.splitext(spec)[1].lower()
        return ext in _AUDIO_EXTS and os.path.isfile(spec)

    def _ensure_enrolled(self, file_path: str, force: bool = False) -> Optional[str]:
        """Upload a local 3-8s reference audio clip to POST /v1/voices once per server/file."""
        abs_path = os.path.abspath(file_path)
        mtime = os.path.getmtime(abs_path)
        cache_key = (self.server_url, abs_path)

        with _ENROLL_LOCK:
            cached = _ENROLLED_VOICES.get(cache_key)
            if not force and cached is not None and cached[0] == mtime:
                return cached[1]

            voice_name = _safe_enrolled_name(abs_path)
            filename = os.path.basename(abs_path)
            logger.info(f"VieNeuTTS enrolling reference audio '{filename}' as voice '{voice_name}'")
            with open(abs_path, "rb") as f:
                res = self.session.post(
                    f"{self.server_url}/v1/voices",
                    headers=self._headers(),
                    data={
                        "name": voice_name,
                        "denoise": "true",
                        "description": "LiveTalking reference clip",
                    },
                    files={"file": (filename, f)},
                    timeout=(self.connect_timeout, 30),
                )
            if res.status_code != 200:
                logger.error(f"VieNeuTTS voice enrollment failed (HTTP {res.status_code}): {res.text[:300]}")
                return None

            _ENROLLED_VOICES[cache_key] = (mtime, voice_name)
            return voice_name

    def _resolve_voice(self, voice_spec: str) -> tuple[Optional[str], Optional[str]]:
        """Resolve voice specification -> (voice_name_or_None, enrolled_local_file_or_None)."""
        spec = (voice_spec or "").strip()
        if not spec:
            return None, None
        if spec.lower().endswith(".onnx"):
            if not self._warned_onnx_ref:
                logger.warning(
                    f"VieNeuTTS ignoring Piper .onnx REF_FILE='{spec}'; falling back to server default voice."
                )
                self._warned_onnx_ref = True
            return None, None
        if self._is_local_audio_file(spec):
            enrolled = self._ensure_enrolled(spec)
            return enrolled, spec
        return spec, None

    def _close_active_response(self, force_socket_close: bool = False) -> None:
        with self._resp_lock:
            resp = self._active_resp
            self._active_resp = None
        if resp is not None:
            if force_socket_close:
                try:
                    if getattr(resp, "raw", None) is not None:
                        resp.raw.close()
                except Exception:
                    pass
            try:
                resp.close()
            except Exception:
                pass

    def flush_talk(self):
        super().flush_talk()
        self._close_active_response(force_socket_close=True)

    def stop_tts(self):
        self._close_active_response(force_socket_close=True)
        try:
            self.session.close()
        except Exception:
            pass

    def _emit_frame(self, frame: np.ndarray, textevent: dict, status: Optional[str] = None, text: str = "") -> None:
        eventpoint = {}
        if status is not None:
            eventpoint = {"status": status, "text": text}
        if textevent:
            eventpoint.update(**textevent)
        self.parent.put_audio_frame(frame, eventpoint)

    def txt_to_audio(self, msg: tuple[str, dict]):
        text, textevent = msg
        text = (text or "").strip()
        if not text:
            return

        tts_opts = textevent.get("tts", {}) if isinstance(textevent, dict) else {}
        voice_spec = (
            tts_opts.get("voice")
            or tts_opts.get("ref_file")
            or getattr(self.opt, "REF_FILE", "")
            or ""
        )
        voice_name, local_ref_path = self._resolve_voice(voice_spec)

        payload: dict = {
            "model": tts_opts.get("model") or self.model,
            "input": text,
            "response_format": "pcm",
            "stream_format": "audio",
            "sample_rate": self.sample_rate,
        }
        if voice_name:
            payload["voice"] = voice_name
        for key in _SAMPLING_KEYS:
            if key in tts_opts and tts_opts[key] is not None:
                payload[key] = tts_opts[key]

        t0 = time.perf_counter()
        chunk_bytes = self.chunk * 2  # 16-bit mono PCM: 2 bytes per sample (640B = 20ms @ 16kHz)
        re_enrolled = False

        for attempt in range(3):
            if self.state != State.RUNNING:
                return

            res: Optional[requests.Response] = None
            stream_completed = False
            try:
                res = self.session.post(
                    f"{self.server_url}/v1/audio/speech",
                    json=payload,
                    headers=self._headers(),
                    stream=True,
                    timeout=(self.connect_timeout, self.read_timeout),
                )
                with self._resp_lock:
                    self._active_resp = res

                # Handle server busy (429) with brief backoff
                if res.status_code == 429 and attempt < 2:
                    retry_after = float(res.headers.get("Retry-After", "0.5"))
                    self._close_active_response(force_socket_close=True)
                    wait_s = min(max(retry_after, 0.2), 1.5)
                    logger.warning(f"VieNeuTTS server busy (429), retrying in {wait_s:.2f}s...")
                    time.sleep(wait_s)
                    continue

                # If server restarted and forgot an enrolled local clip, re-enroll once
                if (
                    res.status_code == 400
                    and local_ref_path
                    and not re_enrolled
                    and "unknown voice" in res.text.lower()
                ):
                    self._close_active_response(force_socket_close=True)
                    re_enrolled = True
                    new_voice = self._ensure_enrolled(local_ref_path, force=True)
                    if new_voice:
                        payload["voice"] = new_voice
                        continue

                if res.status_code != 200:
                    logger.error(f"VieNeuTTS HTTP {res.status_code}: {res.text[:300]}")
                    return

                buf = bytearray()
                first_chunk_logged = False
                emitted_any = False
                total_samples = 0

                for raw_chunk in res.iter_content(chunk_size=None):
                    if self.state != State.RUNNING:
                        logger.info("VieNeuTTS stream interrupted")
                        return
                    if not raw_chunk:
                        continue

                    if not first_chunk_logged:
                        logger.info(f"-------vieneu tts ttfa: {(time.perf_counter() - t0) * 1000:.0f}ms")
                        first_chunk_logged = True

                    buf.extend(raw_chunk)
                    n_frames = len(buf) // chunk_bytes
                    if n_frames > 0:
                        take = n_frames * chunk_bytes
                        pcm = np.frombuffer(buf[:take], dtype="<i2").astype(np.float32) / 32768.0
                        del buf[:take]

                        for i in range(n_frames):
                            if self.state != State.RUNNING:
                                logger.info("VieNeuTTS stream interrupted during frame push")
                                return
                            frame = pcm[i * self.chunk:(i + 1) * self.chunk]
                            status = "start" if not emitted_any else None
                            self._emit_frame(frame, textevent, status=status, text=text)
                            emitted_any = True
                            total_samples += self.chunk

                stream_completed = True

                # Flush trailing partial frame (< 20 ms) and send 'end' marker
                if self.state == State.RUNNING:
                    usable = (len(buf) // 2) * 2
                    if usable > 0:
                        tail = np.frombuffer(buf[:usable], dtype="<i2").astype(np.float32) / 32768.0
                        padded = np.zeros(self.chunk, dtype=np.float32)
                        padded[:tail.shape[0]] = tail
                        total_samples += tail.shape[0]
                        if not emitted_any:
                            self._emit_frame(padded, textevent, status="start", text=text)
                            self._emit_frame(np.zeros(self.chunk, dtype=np.float32), textevent, status="end", text=text)
                        else:
                            self._emit_frame(padded, textevent, status="end", text=text)
                        emitted_any = True
                    elif emitted_any:
                        self._emit_frame(np.zeros(self.chunk, dtype=np.float32), textevent, status="end", text=text)
                    else:
                        logger.warning(f"VieNeuTTS produced empty audio for text: {text}")

                    elapsed = time.perf_counter() - t0
                    audio_s = total_samples / float(self.sample_rate)
                    rtf_str = f"{elapsed / audio_s:.2f}" if audio_s > 0 else "-"
                    logger.info(
                        f"-------vieneu tts done: {elapsed:.2f}s (audio={audio_s:.2f}s, rtf={rtf_str})"
                    )
                return

            except Exception as e:
                if self.state != State.RUNNING:
                    logger.info(f"VieNeuTTS stream cancelled ({type(e).__name__})")
                    return
                logger.exception("vieneutts")
                return
            finally:
                self._close_active_response(force_socket_close=not stream_completed)
