###############################################################################
#  Avatar 相关 API 路由 —— 形象生成任务 与 形象管理（avatars）
#
#  生成任务：/api/avatar/task*（触发各模型的 genavatar 生成形象数据）。
#  形象管理：SQLite 元数据 CRUD + 创建时触发生成任务 + 缩略图地址/图片服务。
###############################################################################

import os
import json
import uuid
import shutil
from urllib.parse import quote

from aiohttp import web

from server import admin_db
from server.task_manager import task_manager
from utils.logger import logger


# ─── 通用工具 ──────────────────────────────────────────────────────────────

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


# ─── 形象生成任务 ──────────────────────────────────────────────────────────

async def save_uploaded_part(part, temp_dir):
    """把 multipart 文件字段落盘到临时目录，返回文件路径"""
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
    解析生成任务参数：支持 multipart 上传（video_file）或 JSON 请求体。
    返回参数字典，上传的视频已落盘为路径。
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
    校验任务参数并构建 task_manager.add_task 所需的配置。
    返回 {model_type, avatar_id, task_params, task_id, notify_url}；参数非法时抛 ValueError。
    """
    # multipart 表单里字段名可能是 model 或 model_type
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


# ─── 形象管理 ──────────────────────────────────────────────────────────────

def _sync_avatars_from_disk(request):
    """把 data/avatars 下已存在但数据库没有记录的形象补登记为 completed。"""
    root = _avatars_root(request)
    if not os.path.isdir(root):
        return
    known = {a['avatar_id'] for a in admin_db.list_avatars()}
    # 通过 /avatar.html 等入口发起、仍在生成中的任务，按真实状态登记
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
    """返回可用的缩略图相对路径：优先 thumbnail.jpg，回退首帧；都没有时返回 None。"""
    for rel in ('thumbnail.jpg', os.path.join('full_imgs', '00000000.png')):
        if os.path.isfile(os.path.join(avatar_dir, rel)):
            return rel
    return None


async def list_avatars(request):
    """GET /api/avatar —— 返回全部形象元数据，thumbnail 为缩略图接口的完整地址。"""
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
    POST /api/avatar —— 新增形象元数据，并触发形象生成任务（等价于内部调用 create_avatar_task）。
    支持 multipart 上传视频（video_file 等）或 JSON；带视频时 status 置为 pending。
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

            # 先落库（pending），再由任务线程回写 running/completed/failed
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
    """PUT /api/avatar/{avatar_id} —— 仅更新名称与描述。"""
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
    """DELETE /api/avatar/{avatar_id} —— 删除元数据与 data/avatars/<id> 目录。"""
    try:
        avatar_id = request.match_info.get('avatar_id')
        if not avatar_id:
            return json_error("avatar_id is required", status=400)

        avatars_root = _avatars_root(request)
        avatar_dir = os.path.abspath(os.path.join(avatars_root, avatar_id))

        # 安全检查：防止路径穿越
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
    """GET /api/avatar/{avatar_id}/thumbnail —— 返回缩略图，回退首帧。"""
    try:
        avatar_id = request.match_info.get('avatar_id')
        avatars_root = _avatars_root(request)
        avatar_dir = os.path.abspath(os.path.join(avatars_root, avatar_id or ''))

        # 安全检查：防止路径穿越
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


# ─── 路由注册 ──────────────────────────────────────────────────────────────

def setup_avatar_routes(app):
    # 形象生成任务（字面路径先于 {avatar_id} 动态路径注册）
    app.router.add_post("/api/avatar/task", create_avatar_task)
    app.router.add_get("/api/avatar/task/{task_id}", get_avatar_task_status)
    app.router.add_delete("/api/avatar/task/{task_id}", delete_avatar_task)
    app.router.add_get("/api/avatar/tasks", list_avatar_tasks)

    # 形象管理
    app.router.add_get("/api/avatar", list_avatars)
    app.router.add_post("/api/avatar", create_avatar)
    app.router.add_put("/api/avatar/{avatar_id}", update_avatar)
    app.router.add_delete("/api/avatar/{avatar_id}", delete_avatar)
    app.router.add_get("/api/avatar/{avatar_id}/thumbnail", get_avatar_thumbnail)
