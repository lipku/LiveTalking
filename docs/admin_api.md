# Admin API Documentation

Base URL: `http://<host>:<listenport>`

This document covers global configuration and active session queries. For avatar CRUD operations, see the "Avatar Management API" section in [avatar_api.md](avatar_api.md).

---

## 1. Get Global Configuration

```
GET /api/admin/config
```

Returns the global configuration parameters loaded at server startup (from CLI arguments / YAML configuration).

**Request Parameters**: None

**Response**:

```json
{
  "code": 0,
  "msg": "ok",
  "data": {
    "config": {
      "config": "config.yaml",
      "fps": 25,
      "l": 10,
      "m": 8,
      "r": 10,
      "model": "wav2lip",
      "avatar_id": "wav2lip256_avatar1",
      "batch_size": 16,
      "modelres": 192,
      "modelfile": "",
      "customvideo_config": "",
      "tts": "edgetts",
      "REF_FILE": "zh-CN-YunxiaNeural",
      "REF_TEXT": null,
      "TTS_SERVER": "http://127.0.0.1:9880",
      "llm_provider": "dashscope",
      "llm_model": "",
      "transport": "webrtc",
      "stun": "stun:stun.freeswitch.org:3478",
      "push_url": "http://localhost:1985/rtc/v1/whip/?app=live&stream=livestream",
      "max_session": 5,
      "listenport": 8010,
      "audio_output_device": null,
      "customopt": []
    }
  }
}
```

### Configuration Fields

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `config` | string | "config.yaml" | YAML config file path (empty string skips loading) |
| `fps` | int | 25 | Video frame rate (must be 25) |
| `l` | int | 10 | Audio buffer parameter |
| `m` | int | 8 | Audio buffer parameter |
| `r` | int | 10 | Audio buffer parameter |
| `model` | string | "wav2lip" | Avatar model: `musetalk` / `wav2lip` / `ultralight` (fixed at startup) |
| `avatar_id` | string | "wav2lip256_avatar1" | Default avatar ID (directory name under `data/avatars`) |
| `batch_size` | int | 16 | Inference batch size |
| `modelres` | int | 192 | Model resolution |
| `modelfile` | string | "" | Custom model file path |
| `customvideo_config` | string | "" | Custom action JSON file path |
| `tts` | string | "edgetts" | TTS plugin |
| `REF_FILE` | string | "zh-CN-YunxiaNeural" | TTS reference audio file or voice model ID |
| `REF_TEXT` | string | null | TTS reference text |
| `TTS_SERVER` | string | "http://127.0.0.1:9880" | TTS server URL |
| `llm_provider` | string | "dashscope" | LLM provider: `dashscope` / `orcarouter` |
| `llm_model` | string | "" | LLM model name; empty uses the provider default |
| `transport` | string | "webrtc" | Output transport mode: `rtcpush` / `webrtc` / `rtmp` / `virtualcam` |
| `stun` | string | "stun:stun.freeswitch.org:3478" | STUN server URL; empty string disables STUN |
| `push_url` | string | — | RTCPush target URL |
| `max_session` | int | 5 | Maximum concurrent sessions |
| `listenport` | int | 8010 | HTTP listen port |
| `audio_output_device` | int | null | Audio output device index (`virtualcam` only; `null` for system default) |
| `customopt` | array | [] | Custom action configuration (parsed) |

---

## 2. List Active Sessions

```
GET /api/admin/sessions
```

Returns all currently active sessions along with their status and configuration.

**Request Parameters**: None

**Response**:

```json
{
  "code": 0,
  "msg": "ok",
  "data": {
    "sessions": [
      {
        "sessionid": "uuid-string",
        "speaking": true,
        "recording": false,
        "model": "musetalk",
        "avatar_id": "avatar1",
        "REF_FILE": "zh-CN-YunxiaNeural",
        "transport": "webrtc",
        "batch_size": 16,
        "customopt": []
      }
    ]
  }
}
```

### Session Fields

| Field | Type | Description |
|-------|------|-------------|
| `sessionid` | string | Unique session identifier |
| `speaking` | bool | Whether the avatar is currently speaking |
| `recording` | bool | Whether the session is currently recording |
| `model` | string | Avatar model used by the session |
| `avatar_id` | string | Avatar ID used by the session |
| `REF_FILE` | string | TTS reference file / voice model ID |
| `transport` | string | Transport mode |
| `batch_size` | int | Inference batch size |
| `customopt` | array | Custom action configuration |

---
