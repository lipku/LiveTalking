# Avatar Generation API Documentation

Base URL: `http://<host>:<listenport>`

---

## 1. Create Avatar Generation Task

```
POST /api/avatar/task
```

**Content-Type**: `application/json` or `multipart/form-data` (when uploading a file)

| Parameter | Required | Type | Default | Description |
|-----------|----------|------|---------|-------------|
| `model` | Yes | string | — | Model type: `wav2lip` / `musetalk` (generatable) |
| `avatar_id` | Yes | string | — | Unique avatar identifier |
| `video_file` | No | file | — | Uploaded video file (multipart), saved to `./data/tmp/` |
| `video_path` | Conditional | string | — | Local path to video file (required if `video_file` is not uploaded) |
| `img_size` | No | int | 256 | Output image size |
| `nosmooth` | No | bool | false | Disable face detection smoothing |
| `bbox_shift` | No | int | 0 | Bounding box shift (`musetalk`) |
| `extra_margin` | No | int | 10 | Extra margin for face cropping (`musetalk`) |
| `pads` | No | string | "0 10 0 0" | Padding: top bottom left right (space-separated) |
| `parsing_mode` | No | string | "jaw" | Face parsing mode (`musetalk`) |
| `version` | No | string | "v15" | MuseTalk version: `v1` / `v15` |
| `face_det_batch_size` | No | int | 16 | Face detection batch size (`wav2lip`) |
| `task_id` | No | string | Auto UUID | Custom task ID |
| `notifyurl` | No | string | — | Callback URL for POST notifications on task status changes |

**Response**:

```json
{
  "code": 0,
  "msg": "ok",
  "data": {
    "task_id": "uuid-string"
  }
}
```

---

## 2. Query Task Status

```
GET /api/avatar/task/{task_id}
```

**Path Parameter**: `task_id` — Task ID returned when creating the task

**Response**:

```json
{
  "code": 0,
  "msg": "ok",
  "data": {
    "task_id": "uuid-string",
    "model_type": "musetalk",
    "avatar_id": "avatar1",
    "status": "running",
    "progress": 45,
    "error_msg": "",
    "notify_url": "",
    "start_time": 1713916800.0,
    "end_time": null,
    "duration": 30.5
  }
}
```

`status` values: `pending` -> `running` -> `completed` / `failed`

`progress`: integer from `0` to `100`

---

## 3. List All Tasks

```
GET /api/avatar/tasks
```

**Response**:

```json
{
  "code": 0,
  "msg": "ok",
  "data": {
    "tasks": [
      { "task_id": "...", "status": "completed", "progress": 100 },
      { "task_id": "...", "status": "running", "progress": 30 }
    ]
  }
}
```

Sorted by `start_time` in descending order.

---

## 4. Delete Task

```
DELETE /api/avatar/task/{task_id}
```

**Path Parameter**: `task_id`

**Response**:

```json
// Success
{ "code": 0, "msg": "ok", "data": { "msg": "Task deleted" } }

// Failure - task not found
{ "code": -1, "msg": "Task not found" }

// Failure - task cannot be deleted
{ "code": -1, "msg": "Task is in running state, cannot delete" }
```

Only tasks in the `pending` state can be deleted.

---

# Avatar Management API

Avatar metadata is stored in the `avatars` table of the SQLite database `data/admin.db`; avatar asset files (`full_imgs/`, etc.) are produced by generation tasks. `POST /api/avatar` writes the metadata and triggers a generation task in a single request (internally equivalent to calling `POST /api/avatar/task`). The generation status is automatically updated by the task thread, so the frontend only needs to poll `GET /api/avatar/task/{task_id}` to display progress.

> `GET /api/avatar` can scan `data/avatars/` to automatically register existing avatars that do not yet have metadata records (`status: "completed"`, or the active task's status if a generation task is still in progress). This logic is provided by `_sync_avatars_from_disk()` and is currently disabled by default.

## 5. List Avatars

```
GET /api/avatar
```

**Response**:

```json
{
  "code": 0,
  "msg": "ok",
  "data": {
    "avatars": [
      {
        "avatar_id": "my_avatar_001",
        "name": "My Digital Human",
        "description": "",
        "model_type": "wav2lip",
        "status": "completed",
        "thumbnail": "http://192.168.1.10:8010/api/avatar/my_avatar_001/thumbnail",
        "created_at": "2026-10-06T12:00:00",
        "updated_at": "2026-10-06T12:05:00"
      }
    ]
  }
}
```

Sorted by `created_at` in descending order. `status` values: `pending` / `running` / `completed` / `failed` / `''`, automatically updated by the generation task thread.

`thumbnail` is the full URL to the avatar's thumbnail endpoint (can be used directly in `<img src>`), built from the current request's scheme and host; it is an empty string if neither `thumbnail.jpg` nor the first frame exists under `data/avatars/<avatar_id>/`. The frontend does not need to construct the thumbnail URL manually.

---

## 6. Create Avatar (and Trigger Generation Task)

```
POST /api/avatar
```

**Content-Type**: `multipart/form-data` (uploading a video) or `application/json` (metadata only)

| Parameter | Required | Type | Description |
|-----------|----------|------|-------------|
| `avatar_id` | Yes | string | Unique avatar identifier (primary key) |
| `name` | No | string | Display name |
| `description` | No | string | Description |
| `model` / `model_type` | Required with video | string | Model type: `wav2lip` / `musetalk` |
| `video_file` | Required with video | file | Avatar video (multipart upload) |
| `video_path` | No | string | Local video path (replaces `video_file` in JSON mode) |
| Other task parameters | No | - | Same as "Create Avatar Generation Task" (`img_size`, `pads`, `nosmooth`, `bbox_shift`, etc.) |

When a video is provided, metadata is first saved with status `pending` and the generation task is started; without a video, only the metadata is inserted or updated.

**Response**:

```json
// With video: returns task_id
{ "code": 0, "msg": "ok", "data": { "avatar_id": "my_avatar_001", "task_id": "b5f..." } }

// Metadata only: task_id is null
{ "code": 0, "msg": "ok", "data": { "avatar_id": "my_avatar_001", "task_id": null } }

// Failure - missing avatar_id
{ "code": -1, "msg": "avatar_id is required" }
```

If `avatar_id` already exists, an upsert is performed and omitted fields retain their existing values.

---

## 7. Update Avatar

```
PUT /api/avatar/{avatar_id}
```

**Path Parameter**: `avatar_id`

**Content-Type**: `application/json`

Only `name` and `description` can be updated (both optional; omitted fields retain their existing values). `model_type` and `status` cannot be modified manually; generation status is written back automatically by the task thread.

**Response**:

```json
{ "code": 0, "msg": "ok", "data": { "avatar_id": "my_avatar_001" } }
```

---

## 8. Get Avatar Thumbnail

```
GET /api/avatar/{avatar_id}/thumbnail
```

**Path Parameter**: `avatar_id`

**Response**:

- Success: Returns image binary (prefers `data/avatars/<avatar_id>/thumbnail.jpg`, falls back to `full_imgs/00000000.png`, with `Cache-Control: no-store`)
- Failure: `{ "code": -1, "msg": "Thumbnail not found" }` (HTTP 404)
- Failure: `{ "code": -1, "msg": "Invalid avatar_id" }` (path traversal protection)

This endpoint URL matches the `thumbnail` field returned by `GET /api/avatar`, so the frontend can use it directly.

---

## 9. Delete Avatar

```
DELETE /api/avatar/{avatar_id}
```

**Path Parameter**: `avatar_id`

**Response**:

```json
// Success
{ "code": 0, "msg": "ok", "data": { "msg": "Avatar my_avatar_001 deleted" } }

// Failure - invalid avatar_id
{ "code": -1, "msg": "Invalid avatar_id" }
```

Deletes both the database record and the `data/avatars/<avatar_id>/` directory (ignored if the directory does not exist). This operation is irreversible.

---

## Usage

Clicking the "Use" button on the avatar management page (`web/avatars.html` / `web/avatars-en.html`) opens:

```
/index.html?avatar=<avatar_id>
```

The main page reads the `avatar` query parameter and pre-fills the "Avatar ID" field, sending it in the `/offer` request body when connecting. The server then loads `data/avatars/<avatar_id>` (the model still uses the startup `--model` argument).

---

## Model-Specific Parameters

| model | Specific Parameters | Generation Module |
|-------|---------------------|-------------------|
| `wav2lip` | `face_det_batch_size`, `pads`, `nosmooth`, `img_size` | `avatars/wav2lip/genavatar.py` |
| `musetalk` | `bbox_shift`, `extra_margin`, `parsing_mode`, `version` | `avatars/musetalk/genavatar.py` |

## Generation Output

Avatar data is saved under `data/avatars/<avatar_id>/`, containing `full_imgs/`, `face_imgs/`, `coords.pkl`, and model-specific files. Upon completion, the first frame is automatically written to `thumbnail.jpg` (for display on the avatar management page; failures only log a warning and do not affect task status). Once generated, the server can be started directly with `--avatar_id <avatar_id>`.
