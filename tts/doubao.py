import os
import base64
import time
import json
import uuid
import numpy as np
import resampy
import requests
from typing import Iterator

from utils.logger import logger
from .base_tts import BaseTTS, State
from registry import register

# Volcengine Doubao TTS - HTTP Chunked unidirectional streaming synthesis API
# Reference: https://docs.volcengine.com/docs/6561/2528925
URL = "https://openspeech.bytedance.com/api/v3/tts/unidirectional"
END_CODE = 20000000  # Server-side end-of-stream marker


@register("tts", "doubao")
class DoubaoTTS(BaseTTS):
    """Doubao TTS (Volcengine) — unidirectional streaming synthesis over HTTP Chunked protocol.

    Accepts text in one shot and streams audio back; supports multiple languages and dialects.

    Requires environment variable DOUBAO_API_KEY (Volcengine Console > API Key Management).
    REF_FILE is used as the speaker ID, e.g., zh_female_vv_uranus_bigtts.
    """

    def __init__(self, opt, parent):
        super().__init__(opt, parent)

        # Obtain API Key from Console > API Key Management
        self.api_key = os.getenv("DOUBAO_API_KEY")
        # X-Api-Resource-Id: seed-tts-2.0 (LLM 2.0 voices) / seed-icl-2.0 (voice cloning)
        self.resource_id = getattr(opt, "doubao_resource_id", "seed-tts-2.0")
        # Speaker ID, reusing REF_FILE parameter
        self.voice = opt.REF_FILE or "zh_female_vv_uranus_bigtts" 

        # Audio params: format supports mp3 / pcm / ogg_opus / wav; pcm recommended for streaming
        self.audio_format = getattr(opt, "doubao_audio_format", "pcm")
        self.src_sr = int(getattr(opt, "doubao_sample_rate", self.sample_rate))

        # Reuse HTTP connection (Connection: keep-alive)
        self.session = requests.Session()

        if not self.api_key:
            logger.warning("DoubaoTTS: DOUBAO_API_KEY is not set, please set the environment variable")

        logger.info(
            f"DoubaoTTS init: resource_id={self.resource_id}, voice={self.voice}, "
            f"format={self.audio_format}, sample_rate={self.src_sr}"
        )

    def txt_to_audio(self, msg: tuple[str, dict]):
        text, textevent = msg

        # Per-message speaker / model version override
        tts_cfg = textevent.get("tts", {})
        speaker = tts_cfg.get("ref_file", self.voice)
        resource_id = tts_cfg.get("resource_id", self.resource_id)

        self.stream_tts(
            self._synthesize(text=text, speaker=speaker, resource_id=resource_id),
            msg,
        )

    # ── API Call ──────────────────────────────────────────────

    def _synthesize(self, text: str, speaker: str, resource_id: str) -> Iterator[bytes]:
        """Call unidirectional streaming API and yield decoded audio bytes chunk by chunk."""
        headers = {
            "X-Api-Key": self.api_key,
            "X-Api-Resource-Id": resource_id,
            "X-Api-Request-Id": str(uuid.uuid4()),
            "Content-Type": "application/json",
            "Connection": "keep-alive",
            "X-Control-Require-Usage-Tokens-Return": "*",
        }

        payload = {
            "req_params": {
                "text": text,
                "speaker": speaker,
                "audio_params": {
                    "format": self.audio_format,
                    "sample_rate": self.src_sr,
                },
            }
        }

        start = time.perf_counter()
        logger.info(f"DoubaoTTS POST speaker={speaker} text={text[:60]}...")

        try:
            with self.session.post(
                URL, headers=headers, json=payload, stream=True, timeout=120
            ) as res:
                if res.status_code != 200:
                    logger.error("DoubaoTTS server error: %s", res.text)
                    return

                first = True
                for line in res.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        logger.error("DoubaoTTS failed to parse response line: %s", line)
                        continue

                    code = data.get("code", 0)
                    if code == 0:
                        b64 = data.get("data")
                        if not b64:
                            continue
                        if first:
                            end = time.perf_counter()
                            logger.info(f"doubao tts Time to first chunk: {end - start}s")
                            first = False
                        if self.state == State.RUNNING:
                            yield base64.b64decode(b64)
                    elif code == END_CODE:
                        break
                    else:
                        logger.error("DoubaoTTS error response: %s", data)
                        break

        except requests.exceptions.Timeout:
            logger.error("DoubaoTTS request timeout")
        except Exception:
            logger.exception("DoubaoTTS synthesize error")

    # ── stream -> frames (same pattern as omnitts / fish) ─────

    def stream_tts(self, audio_stream: Iterator[bytes], msg: tuple[str, dict]):
        text, textevent = msg
        first = True
        last_stream = np.array([], dtype=np.float32)

        for chunk in audio_stream:
            if not chunk or len(chunk) == 0:
                continue

            # Raw PCM 16-bit → float32
            stream = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32767

            # Resample to 16kHz when sample rates do not match
            if self.src_sr != self.sample_rate:
                stream = resampy.resample(
                    x=stream, sr_orig=self.src_sr, sr_new=self.sample_rate
                )

            # Prepend leftover samples from previous chunk
            if last_stream.shape[0] > 0:
                stream = np.concatenate([last_stream, stream])

            total = stream.shape[0]
            idx = 0
            while total - idx >= self.chunk and self.state == State.RUNNING:
                eventpoint = {}
                if first:
                    eventpoint = {"status": "start", "text": text}
                    first = False
                eventpoint.update(**textevent)
                self.parent.put_audio_frame(
                    stream[idx : idx + self.chunk], eventpoint
                )
                idx += self.chunk

            last_stream = stream[idx:]  # Save partial chunk remainder for next iteration

        # ── Send end marker ──
        eventpoint = {"status": "end", "text": text}
        eventpoint.update(**textevent)
        self.parent.put_audio_frame(
            np.zeros(self.chunk, dtype=np.float32), eventpoint
        )

    def stop_tts(self):
        self.session.close()
        logger.info("DoubaoTTS session closed")
