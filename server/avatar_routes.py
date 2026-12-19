###############################################################################
#  Avatar API Routes — Avatar Generation Tasks & Avatar Management (avatars)
#
#  Generation tasks: /api/avatar/task* (triggers each model's genavatar to build avatar data).
#  Avatar management: SQLite metadata CRUD + trigger generation on create + thumbnail URL/image serving.
###############################################################################

import os
import re
import json
import uuid
import shutil
import asyncio
from urllib.parse import quote

import cv2
import numpy as np
import soundfile as sf
from aiohttp import web

from server import admin_db
from server.session_manager import session_manager
from server.task_manager import task_manager
from utils.logger import logger


# ─── Common Utilities ──────────────────────────────────────────────────────

def json_ok(data=None):
    body = {"code": 0, "msg": "ok"}
    if data is not None:
        body["data"] = data
    return web.Response(
        content_type="application/json",
        text=json.dumps(body, ensure_ascii=False),
    )


def json_error(msg: str, code: int = -1, status: int = 200):
    return web.Response(
        status=status,
        content_type="application/json",
        text=json.dumps({"code": code, "msg": str(msg)}, ensure_ascii=False),
    )


def _data_path(request):
    opt = request.app.get("opt")
    return getattr(opt, 'data_path', './data') if opt else './data'


def _avatars_root(request):
    return os.path.abspath(os.path.join(_data_path(request), 'avatars'))


# ─── Avatar Generation Tasks ───────────────────────────────────────────────

async def save_uploaded_part(part, temp_dir):
    """Save a multipart file field to the temp directory and return the file path"""
    filename = os.path.basename(part.filename or 'upload')
    os.makedirs(temp_dir, exist_ok=True)
    path = os.path.join(temp_dir, f"{uuid.uuid4()}_{filename}")
    with open(path, 'wb') as f:
        while True:
            chunk = await part.read_chunk()
            if not chunk:
                break
            f.write(chunk)
    return path


async def read_task_params(request):
    """
    Parse generation task parameters: supports multipart upload (video_file) or JSON body.
    Returns a parameter dictionary with uploaded video saved to disk as a path.
    """
    if request.content_type == 'multipart/form-data':
        reader = await request.multipart()
        params = {}
        video_path = None
        temp_dir = os.path.abspath('./data/tmp')

        while True:
            part = await reader.next()
            if part is None:
                break

            if part.name == 'video_file':
                video_path = await save_uploaded_part(part, temp_dir)
            else:
                value = await part.text()
                params[part.name] = value

        if video_path:
            params['video_path'] = video_path
    else:
        params = await request.json()

    return params


def build_task_spec(request, params):
    """
    Validate task parameters and build configuration for task_manager.add_task.
    Returns {model_type, avatar_id, task_params, task_id, notify_url}; raises ValueError on invalid params.
    """
    # Multipart form field name may be model or model_type
    model_type = params.get('model') or params.get('model_type')
    avatar_id = params.get('avatar_id')

    if not model_type or not avatar_id:
        raise ValueError("model and avatar_id are required")

    if not params.get('video_path'):
        raise ValueError("video_file or video_path is required")

    data_path = _data_path(request)

    video_path = params['video_path']
    if not os.path.isabs(video_path):
        video_path = os.path.join(data_path, video_path)

    task_params = {
        "video_path": video_path,
        "save_path": os.path.join(data_path, 'avatars'),
        "img_size": int(params.get('img_size', 256)),
        "nosmooth": params.get('nosmooth', 'false').lower() == 'true' if isinstance(params.get('nosmooth'), str) else params.get('nosmooth', False),
        "bbox_shift": int(params.get('bbox_shift', 0)),
        "extra_margin": int(params.get('extra_margin', 10)),
        "parsing_mode": params.get('parsing_mode', 'jaw'),
        "version": params.get('version', 'v15'),
        "face_det_batch_size": int(params.get('face_det_batch_size', 16)),
    }

    # Handle pads string "0 10 0 0"
    pads_str = params.get('pads', "0 10 0 0")
    if isinstance(pads_str, str):
        task_params['pads'] = [int(x) for x in pads_str.split()]
    else:
        task_params['pads'] = pads_str

    return {
        "model_type": model_type,
        "avatar_id": avatar_id,
        "task_params": task_params,
        "task_id": params.get('task_id'),
        "notify_url": params.get('notifyurl'),
    }


async def create_avatar_task(request):
    """
    POST /api/avatar/task
    Parameters: model, avatar_id, video_file (upload), video_path (local), ...
    """
    try:
        params = await read_task_params(request)
        spec = build_task_spec(request, params)

        task_id = task_manager.add_task(
            spec['model_type'], spec['avatar_id'], spec['task_params'],
            task_id=spec['task_id'], notify_url=spec['notify_url'],
        )
        return json_ok(data={"task_id": task_id})

    except ValueError as e:
        return json_error(str(e))
    except Exception as e:
        logger.exception("create_avatar_task error:")
        return json_error(str(e))


async def get_avatar_task_status(request):
    """
    GET /api/avatar/task/{task_id}
    """
    task_id = request.match_info.get('task_id')
    task = task_manager.get_task(task_id)
    if not task:
        return json_error("Task not found", code=404)

    return json_ok(data=task.to_dict())


async def list_avatar_tasks(request):
    """
    GET /api/avatar/tasks
    """
    tasks = task_manager.list_tasks()
    return json_ok(data={"tasks": tasks})


async def delete_avatar_task(request):
    """
    DELETE /api/avatar/task/{task_id}
    """
    task_id = request.match_info.get('task_id')
    success, msg = task_manager.delete_task(task_id)
    if not success:
        return json_error(msg)
    return json_ok(data={"msg": msg})


# ─── Avatar Management ─────────────────────────────────────────────────────

def _sync_avatars_from_disk(request):
    """Register existing avatars under data/avatars missing from DB as completed."""
    root = _avatars_root(request)
    if not os.path.isdir(root):
        return
    known = {a['avatar_id'] for a in admin_db.list_avatars()}
    # Tasks started via /avatar.html etc. that are still generating are registered with their actual status
    running = {}
    for t in task_manager.list_tasks():
        if t['status'] in ('pending', 'running'):
            running.setdefault(t['avatar_id'], t['status'])

    for name in os.listdir(root):
        if name.startswith('.') or name in known:
            continue
        if not os.path.isdir(os.path.join(root, name)):
            continue
        admin_db.upsert_avatar(name, name=name, status=running.get(name, 'completed'))
        logger.info("Registered existing avatar into admin db: %s", name)


def _thumbnail_rel_path(avatar_dir):
    """Return available thumbnail relative path: prefer thumbnail.jpg, fallback to first frame; None if unavailable."""
    for rel in ('thumbnail.jpg', os.path.join('full_imgs', '00000000.png')):
        if os.path.isfile(os.path.join(avatar_dir, rel)):
            return rel
    return None


async def list_avatars(request):
    """GET /api/avatar — Return all avatar metadata with thumbnail as full URL to the thumbnail endpoint."""
    try:
        #_sync_avatars_from_disk(request)
        avatars_root = _avatars_root(request)
        origin = str(request.url.origin())
        avatars = admin_db.list_avatars()
        for item in avatars:
            avatar_id = item.get('avatar_id') or ''
            avatar_dir = os.path.abspath(os.path.join(avatars_root, avatar_id))
            if (avatar_id
                    and avatar_dir.startswith(avatars_root + os.sep)
                    and _thumbnail_rel_path(avatar_dir)):
                item['thumbnail'] = (
                    f"{origin}/api/avatar/{quote(avatar_id, safe='')}/thumbnail"
                )
            else:
                item['thumbnail'] = ''
        return json_ok(data={"avatars": avatars})
    except Exception as e:
        logger.exception("list_avatars error:")
        return json_error(str(e))


async def create_avatar(request):
    """
    POST /api/avatar — Create avatar metadata and trigger generation task (equivalent to calling create_avatar_task).
    Supports multipart video upload (video_file, etc.) or JSON; sets status to pending when video is provided.
    """
    try:
        params = await read_task_params(request)
        avatar_id = (params.get('avatar_id') or '').strip()
        if not avatar_id:
            return json_error("avatar_id is required", status=400)

        model_type = params.get('model') or params.get('model_type') or ''
        task_id = None

        if params.get('video_path'):
            spec = build_task_spec(request, params)
            model_type = spec['model_type']

            # Persist to DB first (pending); task thread will update to running/completed/failed
            admin_db.upsert_avatar(
                avatar_id,
                name=params.get('name'),
                description=params.get('description'),
                model_type=model_type,
                status='pending',
            )
            task_id = task_manager.add_task(
                spec['model_type'], spec['avatar_id'], spec['task_params'],
                task_id=spec['task_id'], notify_url=spec['notify_url'],
            )
        else:
            admin_db.upsert_avatar(
                avatar_id,
                name=params.get('name'),
                description=params.get('description'),
                model_type=model_type,
            )

        return json_ok(data={"avatar_id": avatar_id, "task_id": task_id})
    except ValueError as e:
        return json_error(str(e), status=400)
    except Exception as e:
        logger.exception("create_avatar error:")
        return json_error(str(e))


async def update_avatar(request):
    """PUT /api/avatar/{avatar_id} — Update only name and description."""
    try:
        avatar_id = request.match_info.get('avatar_id')
        if not avatar_id:
            return json_error("avatar_id is required", status=400)

        params = await request.json()
        admin_db.upsert_avatar(
            avatar_id,
            name=params.get('name'),
            description=params.get('description'),
        )
        return json_ok(data={"avatar_id": avatar_id})
    except Exception as e:
        logger.exception("update_avatar error:")
        return json_error(str(e))


async def delete_avatar(request):
    """DELETE /api/avatar/{avatar_id} — Delete metadata and data/avatars/<id> directory."""
    try:
        avatar_id = request.match_info.get('avatar_id')
        if not avatar_id:
            return json_error("avatar_id is required", status=400)

        avatars_root = _avatars_root(request)
        avatar_dir = os.path.abspath(os.path.join(avatars_root, avatar_id))

        # Security check: prevent path traversal
        if avatar_dir != avatars_root and not avatar_dir.startswith(avatars_root + os.sep):
            return json_error("Invalid avatar_id", code=400)

        if os.path.isdir(avatar_dir):
            shutil.rmtree(avatar_dir)
            logger.info(f"Avatar data deleted: {avatar_id}, path={avatar_dir}")

        admin_db.delete_avatar(avatar_id)
        return json_ok(data={"msg": f"Avatar {avatar_id} deleted"})
    except Exception as e:
        logger.exception("delete_avatar error:")
        return json_error(str(e))


async def get_avatar_thumbnail(request):
    """GET /api/avatar/{avatar_id}/thumbnail — Return thumbnail image, falling back to first frame."""
    try:
        avatar_id = request.match_info.get('avatar_id')
        avatars_root = _avatars_root(request)
        avatar_dir = os.path.abspath(os.path.join(avatars_root, avatar_id or ''))

        # Security check: prevent path traversal
        if avatar_dir != avatars_root and not avatar_dir.startswith(avatars_root + os.sep):
            return json_error("Invalid avatar_id", code=400)

        rel = _thumbnail_rel_path(avatar_dir)
        if not rel:
            return json_error("Thumbnail not found", code=404, status=404)

        return web.FileResponse(
            os.path.join(avatar_dir, rel),
            headers={'Cache-Control': 'no-store'},
        )
    except Exception as e:
        logger.exception("get_avatar_thumbnail error:")
        return json_error(str(e))


# ─── Avatar Custom Actions ─────────────────────────────────────────────────

_ACTION_TAG_VALID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,31}$")
_ACTION_TARGET_FPS = 25.0
_ACTION_SAMPLE_RATE = 16000


def _validate_avatar_dir(request, avatar_id):
    avatars_root = _avatars_root(request)
    avatar_dir = os.path.abspath(os.path.join(avatars_root, avatar_id or ''))
    if not avatar_id or (avatar_dir != avatars_root and not avatar_dir.startswith(avatars_root + os.sep)):
        return None
    return avatar_dir


def _decode_audio_to_16k_mono(file_path):
    """Decode an audio/video file to 16kHz mono float32 numpy array using PyAV (with soundfile fallback)."""
    try:
        import av
        container = av.open(file_path)
        try:
            if any(s.type == 'audio' for s in container.streams):
                resampler = av.audio.resampler.AudioResampler(format='flt', layout='mono', rate=_ACTION_SAMPLE_RATE)
                chunks = []
                for frame in container.decode(audio=0):
                    for rf in resampler.resample(frame):
                        chunks.append(rf.to_ndarray().reshape(-1))
                if chunks:
                    return np.concatenate(chunks).astype(np.float32)
        finally:
            container.close()
    except Exception as e:
        logger.warning(f"PyAV audio decode failed for {file_path}, trying soundfile: {e}")

    try:
        import resampy
        data, sr = sf.read(file_path, dtype='float32')
        if data.ndim > 1:
            data = data[:, 0]
        if sr != _ACTION_SAMPLE_RATE and len(data) > 0:
            data = resampy.resample(data, sr, _ACTION_SAMPLE_RATE).astype(np.float32)
        return data
    except Exception as e:
        logger.warning(f"Fallback audio decode failed for {file_path}: {e}")
        return None


def _extract_action_video(
    video_path,
    out_img_dir,
    out_wav_path,
    target_size=None,
    keep_audio=False,
    max_seconds=15.0,
    face_img_size=256,
):
    """Extract 25fps PNG frames (resized to avatar dimensions if available), 16kHz mono WAV,
    and cropped face_imgs + coords.pkl so Wav2Lip can lip-sync directly on the action clip."""
    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or _ACTION_TARGET_FPS
    frames = []
    max_src_frames = int(max_seconds * src_fps) if max_seconds and max_seconds > 0 else 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        if max_src_frames and len(frames) >= max_src_frames:
            break
    cap.release()

    if not frames:
        raise ValueError("Could not read any video frames from uploaded file")

    if os.path.isdir(out_img_dir):
        shutil.rmtree(out_img_dir)
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(os.path.dirname(out_wav_path), exist_ok=True)

    duration = len(frames) / src_fps
    n_target = max(1, int(round(duration * _ACTION_TARGET_FPS)))
    indices = np.linspace(0, len(frames) - 1, n_target).round().astype(int)

    for idx, src_i in enumerate(indices):
        img = frames[src_i]
        if target_size is not None:
            tw, th = target_size
            if img.shape[1] != tw or img.shape[0] != th:
                img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(out_img_dir, f"{idx}.png"), img)

    # 25fps -> 2 audio chunks (20ms each = 320 samples) per frame -> 640 samples/frame at 16kHz
    n_samples = n_target * 640
    audio_data = np.zeros(n_samples, dtype=np.float32)

    if keep_audio:
        extracted = _decode_audio_to_16k_mono(video_path)
        if extracted is not None and len(extracted) > 0:
            copy_len = min(len(extracted), n_samples)
            audio_data[:copy_len] = extracted[:copy_len]

    sf.write(out_wav_path, audio_data, _ACTION_SAMPLE_RATE, subtype="PCM_16")

    # Pre-extract face_imgs + coords.pkl so Wav2Lip can speak while performing this action
    lipsync_ready = False
    try:
        from avatars.wav2lip.genavatar import extract_faces_for_frames
        face_count = extract_faces_for_frames(out_img_dir, img_size=face_img_size)
        lipsync_ready = face_count == n_target
        logger.info(
            f"Extracted action faces for {out_img_dir}: {face_count}/{n_target} frames (lipsync_ready={lipsync_ready})"
        )
    except Exception as e:
        logger.warning(f"Action face extraction skipped/failed for {out_img_dir}: {e}")

    return n_target, round(n_samples / _ACTION_SAMPLE_RATE, 2), lipsync_ready


async def list_avatar_actions(request):
    """GET /api/avatar/{avatar_id}/actions — List all custom actions for an avatar."""
    try:
        avatar_id = request.match_info.get('avatar_id')
        if not _validate_avatar_dir(request, avatar_id):
            return json_error("Invalid avatar_id", code=400, status=400)
        actions = admin_db.list_avatar_actions(avatar_id)
        return json_ok(data={"actions": actions})
    except Exception as e:
        logger.exception("list_avatar_actions error:")
        return json_error(str(e))


async def create_avatar_action(request):
    """
    POST /api/avatar/{avatar_id}/actions
    Multipart fields: tag, description (optional), voice_text (optional echo text),
    keep_audio (optional bool), video_file (required file).
    """
    temp_video_path = None
    try:
        avatar_id = request.match_info.get('avatar_id')
        avatar_dir = _validate_avatar_dir(request, avatar_id)
        if not avatar_dir:
            return json_error("Invalid avatar_id", code=400, status=400)

        if request.content_type != 'multipart/form-data':
            return json_error("multipart/form-data is required", status=400)

        reader = await request.multipart()
        params = {}
        temp_dir = os.path.abspath(os.path.join(_data_path(request), 'tmp'))

        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == 'video_file':
                if part.filename:
                    temp_video_path = await save_uploaded_part(part, temp_dir)
                else:
                    await part.read()
            else:
                params[part.name] = await part.text()

        raw_tag = (params.get('tag') or '').strip().upper()
        if raw_tag == 'WAVING':
            raw_tag = 'WAVE'
        if not raw_tag or raw_tag == 'NONE' or not _ACTION_TAG_VALID_RE.match(raw_tag):
            return json_error("Invalid action tag (use letters, digits, underscores; cannot be NONE)", status=400)
        if not temp_video_path:
            return json_error("video_file is required", status=400)

        description = (params.get('description') or '').strip()
        voice_text = (params.get('voice_text') or '').strip()
        keep_audio = str(params.get('keep_audio', 'false')).lower() in ('true', '1', 'yes', 'on')

        # Detect avatar target frame size & face crop size so action frames match seamlessly
        target_size = None
        first_avatar_frame = os.path.join(avatar_dir, 'full_imgs', '00000000.png')
        if os.path.isfile(first_avatar_frame):
            sample_img = cv2.imread(first_avatar_frame)
            if sample_img is not None:
                target_size = (sample_img.shape[1], sample_img.shape[0])

        face_img_size = 256
        first_face_frame = os.path.join(avatar_dir, 'face_imgs', '00000000.png')
        if os.path.isfile(first_face_frame):
            sample_face = cv2.imread(first_face_frame)
            if sample_face is not None:
                face_img_size = sample_face.shape[0]

        actions_dir = os.path.join(avatar_dir, 'actions')
        tag_slug = raw_tag.lower()
        out_img_dir = os.path.join(actions_dir, tag_slug)
        out_wav_path = os.path.join(actions_dir, f"{tag_slug}.wav")

        loop = asyncio.get_event_loop()
        n_frames, dur_sec, lipsync_ready = await loop.run_in_executor(
            None, _extract_action_video, temp_video_path, out_img_dir, out_wav_path,
            target_size, keep_audio, 15.0, face_img_size
        )

        # Store relative paths from workspace root when possible
        cwd = os.getcwd()
        rel_img = os.path.relpath(out_img_dir, cwd).replace('\\', '/')
        rel_wav = os.path.relpath(out_wav_path, cwd).replace('\\', '/')

        record = admin_db.upsert_avatar_action(
            avatar_id=avatar_id,
            tag=raw_tag,
            description=description,
            imgpath=rel_img,
            audiopath=rel_wav,
            voice_text=voice_text,
        )

        # Hot-reload into any currently active sessions using this avatar
        for sess in list(session_manager.sessions.values()):
            if sess is not None and getattr(sess.opt, 'avatar_id', None) == avatar_id:
                if hasattr(sess, 'load_custom_action'):
                    await loop.run_in_executor(None, sess.load_custom_action, record)

        record['frames'] = n_frames
        record['duration'] = dur_sec
        record['lipsync_ready'] = lipsync_ready
        logger.info(
            f"Custom action saved: avatar={avatar_id}, tag={raw_tag}, audiotype={record['audiotype']}, "
            f"frames={n_frames}, lipsync_ready={lipsync_ready}, voice_text={bool(voice_text)}"
        )
        return json_ok(data={"action": record})
    except ValueError as e:
        return json_error(str(e), status=400)
    except Exception as e:
        logger.exception("create_avatar_action error:")
        return json_error(str(e))
    finally:
        if temp_video_path and os.path.isfile(temp_video_path):
            try:
                os.remove(temp_video_path)
            except OSError:
                pass


async def delete_avatar_action(request):
    """DELETE /api/avatar/{avatar_id}/actions/{tag} — Delete a custom action and its files."""
    try:
        avatar_id = request.match_info.get('avatar_id')
        tag = (request.match_info.get('tag') or '').strip().upper()
        avatar_dir = _validate_avatar_dir(request, avatar_id)
        if not avatar_dir:
            return json_error("Invalid avatar_id", code=400, status=400)

        deleted = admin_db.delete_avatar_action(avatar_id, tag)
        if not deleted:
            return json_error("Action not found", code=404, status=404)

        actions_root = os.path.abspath(os.path.join(avatar_dir, 'actions'))
        img_abs = os.path.abspath(deleted['imgpath'])
        wav_abs = os.path.abspath(deleted['audiopath'])
        if img_abs.startswith(actions_root + os.sep) and os.path.isdir(img_abs):
            shutil.rmtree(img_abs)
        if wav_abs.startswith(actions_root + os.sep) and os.path.isfile(wav_abs):
            os.remove(wav_abs)

        return json_ok(data={"msg": f"Action {deleted['tag']} deleted"})
    except Exception as e:
        logger.exception("delete_avatar_action error:")
        return json_error(str(e))


# ─── Route Registration ────────────────────────────────────────────────────

def setup_avatar_routes(app):
    # Avatar generation tasks (register literal paths before dynamic {avatar_id} paths)
    app.router.add_post("/api/avatar/task", create_avatar_task)
    app.router.add_get("/api/avatar/task/{task_id}", get_avatar_task_status)
    app.router.add_delete("/api/avatar/task/{task_id}", delete_avatar_task)
    app.router.add_get("/api/avatar/tasks", list_avatar_tasks)

    # Avatar management
    app.router.add_get("/api/avatar", list_avatars)
    app.router.add_post("/api/avatar", create_avatar)
    app.router.add_put("/api/avatar/{avatar_id}", update_avatar)
    app.router.add_delete("/api/avatar/{avatar_id}", delete_avatar)
    app.router.add_get("/api/avatar/{avatar_id}/thumbnail", get_avatar_thumbnail)

    # Avatar custom actions
    app.router.add_get("/api/avatar/{avatar_id}/actions", list_avatar_actions)
    app.router.add_post("/api/avatar/{avatar_id}/actions", create_avatar_action)
    app.router.add_delete("/api/avatar/{avatar_id}/actions/{tag}", delete_avatar_action)
