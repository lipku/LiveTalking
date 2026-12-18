# LiveTalking API Documentation

Base URL: `http://<host>:<listenport>`

Except for WebRTC signaling (`/offer`, `/whep`) and file downloads (`/record/{sessionid}`), all endpoints return a unified JSON response format:

```json
{ "code": 0, "msg": "ok", "data": {} }
```

A `code` of `0` indicates success; any non-zero value indicates an error.

---

## 1. WebRTC Offer (JSON)

Exchanges SDP to establish a WebRTC connection, with extra parameters passed in the JSON body.

```
POST /offer
```

**Content-Type**: `application/json`

| Parameter | Required | Type | Default | Description |
|-----------|----------|------|---------|-------------|
| `sdp` | Yes | string | — | WebRTC Offer SDP |
| `type` | Yes | string | — | Must be `offer` |
| `avatar` | No | string | Startup arg | Target avatar ID (directory name under `data/avatars`) |
| `refaudio` | No | string | — | Reference audio |
| `reftext` | No | string | — | Reference text |
| `custom_config` | No | string | — | Custom action orchestration config JSON string |

> The model (`--model`) is fixed at server startup and cannot be switched per session.

**Response** (200):

```json
{
  "sdp": "v=0\r\n...",
  "type": "answer",
  "sessionid": "session-uuid"
}
```

> If the client wants to receive server-pushed events such as subtitles, create a DataChannel before creating the offer. See [11. DataChannel Event Push (Subtitles)](#11-datachannel-event-push-subtitles).

---

## 2. WebRTC Offer (WHEP)

Conforms to the [WHEP protocol](https://datatracker.ietf.org/doc/draft-ietf-wish-whep/) (WebRTC HTTP Egress Protocol).
The SDP offer is sent as raw `application/sdp` text, and extra parameters are passed via the query string.

```
POST /whep
```

**Content-Type**: `application/sdp`

**Query Parameters**:

| Parameter | Required | Type | Default | Description |
|-----------|----------|------|---------|-------------|
| `avatar` | No | string | Startup arg | Target avatar ID (directory name under `data/avatars`) |
| `refaudio` | No | string | — | Reference audio |
| `reftext` | No | string | — | Reference text |
| `custom_config` | No | string | — | Custom action orchestration config JSON string |

**Body**: Raw SDP offer text, for example:

```
v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\n...
```

**Response** (201):

- `Content-Type`: `application/sdp`
- `X-Session-ID`: Generated session ID (UUID)

The response body is the raw SDP answer text:

```
v=0\r\no=- ...\r\n...
```

**Client Example**:

```javascript
const params = new URLSearchParams({
  avatar: 'wav2lip256_avatar1',
  refaudio: 'zh-CN-YunxiaNeural',
});

const res = await fetch('/whep?' + params.toString(), {
  method: 'POST',
  headers: { 'Content-Type': 'application/sdp' },
  body: pc.localDescription.sdp,
});

const answerSdp = await res.text();
const sessionid = res.headers.get('X-Session-ID');
await pc.setRemoteDescription({ type: 'answer', sdp: answerSdp });
```

---

## 3. Text-Driven Speech (Human)

Sends text to drive the digital human to speak, supporting direct echo or LLM chat.

```
POST /human
```

**Content-Type**: `application/json`

| Parameter | Required | Type | Default | Description |
|-----------|----------|------|---------|-------------|
| `sessionid` | Yes | string | — | Session ID |
| `text` | Yes | string | — | Input text |
| `type` | Yes | string | — | `echo`: speak text directly; `chat`: trigger an LLM response |
| `interrupt` | No | bool | false | Whether to interrupt current playback |
| `tts` | No | object | — | Pass-through TTS options (e.g., `voice`, `emotion`) |

**Response**:

```json
{ "code": 0, "msg": "ok" }
```

---

## 4. Audio-Driven Speech (Human Audio)

Uploads an audio file to drive the digital human.

```
POST /humanaudio
```

**Content-Type**: `multipart/form-data`

| Parameter | Required | Type | Description |
|-----------|----------|------|-------------|
| `sessionid` | Yes | string | Session ID |
| `file` | Yes | file | Audio file |

**Response**:

```json
{ "code": 0, "msg": "ok" }
```

---

## 5. Interrupt Speech

Immediately clears the audio queue of the current session.

```
POST /interrupt_talk
```

| Parameter | Required | Type | Description |
|-----------|----------|------|-------------|
| `sessionid` | Yes | string | Session ID |

**Response**:

```json
{ "code": 0, "msg": "ok" }
```

---

## 6. Check Speaking Status

```
POST /is_speaking
```

| Parameter | Required | Type | Description |
|-----------|----------|------|-------------|
| `sessionid` | Yes | string | Session ID |

**Response**:

```json
{
  "code": 0,
  "msg": "ok",
  "data": true
}
```

---

## 7. Recording Control

Controls server-side rendering recording.

```
POST /record
```

| Parameter | Required | Type | Description |
|-----------|----------|------|-------------|
| `sessionid` | Yes | string | Session ID |
| `type` | Yes | string | `start_record`: start recording; `end_record`: stop and finalize |

**Response**:

```json
{ "code": 0, "msg": "ok" }
```

---

## 8. Download Recording

Downloads the recorded MP4 file.

```
GET /record/{sessionid}
```

**Path Parameter**: `sessionid` — Session ID

**Response**: MP4 file stream. Returns 404 if the file does not exist.

---

## 9. Set Custom Action (Audiotype)

```
POST /set_audiotype
```

| Parameter | Required | Type | Description |
|-----------|----------|------|-------------|
| `sessionid` | Yes | string | Session ID |
| `audiotype` | Yes | int | Predefined action/state index |

**Response**:

```json
{ "code": 0, "msg": "ok" }
```

---

## 10. SSE Event Stream

```
GET /sse?sessionid=<sessionid>
```

**Protocol**: Server-Sent Events (SSE)

Used to receive asynchronous **server -> client** status push events (speech events, state changes, etc.).

**Query Parameters**:

| Parameter | Required | Type | Description |
|-----------|----------|------|-------------|
| `sessionid` | Yes | string | Session ID |

**Response Format**: `Content-Type: text/event-stream`

Each event is one line of JSON in the format:

```
data: {"status": "start"}

```

**Client Example**:

```javascript
const es = new EventSource(`/sse?sessionid=${sessionid}`);
es.onmessage = (event) => {
    const data = JSON.parse(event.data);
    // data contains speech status/events pushed by the server
};
es.onerror = () => {
    // On connection error or server disconnect, EventSource reconnects automatically
};

// When disconnecting
es.close();
```

> SSE and DataChannel push from the same message queue — you only need to use one of them.

---

## 11. DataChannel Event Push (Subtitles)

Receives real-time **server -> client** events (subtitles, speech status) over a WebRTC DataChannel as an alternative to SSE.

**Setup**: Before creating the offer, the client creates a data channel with the fixed label `chat`:

```javascript
pc = new RTCPeerConnection(config);

dc = pc.createDataChannel('chat');
dc.addEventListener('message', (evt) => {
    const data = JSON.parse(evt.data);   // Subtitle / status event
});
dc.addEventListener('open',  () => console.log('datachannel open'));
dc.addEventListener('close', () => console.log('datachannel close'));

negotiate();   // Then POST /offer as usual
```

When the server receives the `datachannel`, it creates a message queue for that channel and pushes all `avatar_session` events as JSON strings.

**Server -> Client Messages**:

```json
{ "status": "start", "text": "Hello, welcome to LiveTalking" }
{ "status": "end",   "text": "Hello, welcome to LiveTalking" }
```

| Field | Type | Description |
|-------|------|-------------|
| `status` | string | `start`: sentence playback started; `end`: sentence playback finished |
| `text` | string | Spoken text (can be used to display subtitles) |

> Each sentence emits both `start` and `end` messages; use only `start` when displaying subtitles to avoid duplicates.
> Messages may also include a pass-through `tts` field; if speech recognition is connected, user-side text will include `from: "user"`.

**Client -> Server Messages**:

| Message | Description |
|---------|-------------|
| `ping` | Heartbeat; the server replies with `pong` (echoing any payload after `ping`) |

**Lifecycle**: When the data channel closes, the server cancels the push coroutine and removes the queue from the list without leaking resources. Multiple channels do not interfere with each other.

`web/index.html` and `web/index-en.html` already include this logic — once connected, subtitles scroll automatically in the "Subtitles (DataChannel)" area on the page.
