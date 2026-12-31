###############################################################################
#  服务器路由 — 统一异常处理的 API 路由
###############################################################################

import json
import asyncio
import queue
import threading
from aiohttp import web

from utils.logger import logger


# ─── 路由工具函数 ──────────────────────────────────────────────────────────

def json_ok(data=None):
    """返回成功 JSON 响应"""
    body = {"code": 0, "msg": "ok"}
    if data is not None:
        body["data"] = data
    return web.Response(
        content_type="application/json",
        text=json.dumps(body),
    )


def json_error(msg: str, code: int = -1):
    """返回错误 JSON 响应"""
    return web.Response(
        content_type="application/json",
        text=json.dumps({"code": code, "msg": str(msg)}),
    )


from server.session_manager import session_manager, MaxSessionError
from server.avatar_routes import setup_avatar_routes

def get_session(request, sessionid: str):
    """从 app 中获取 session 实例"""
    return session_manager.get_session(sessionid)


# 音频上传解码/重采样是 CPU 密集操作，放到默认线程池执行，避免阻塞事件循环
# （WebRTC 信令与所有会话共用该 loop）；同一会话串行、跨会话并行
_humanaudio_lock_guard = threading.Lock()


def _get_humanaudio_lock(avatar_session):
    """同一会话的上传需要串行（分块入队不能交错），不同会话之间可以并行"""
    lock = getattr(avatar_session, '_humanaudio_lock', None)
    if lock is None:
        with _humanaudio_lock_guard:
            lock = getattr(avatar_session, '_humanaudio_lock', None)
            if lock is None:
                lock = threading.Lock()
                avatar_session._humanaudio_lock = lock
    return lock


def _put_audio_file_serialized(avatar_session, filebytes, datainfo):
    with _get_humanaudio_lock(avatar_session):
        avatar_session.put_audio_file(filebytes, datainfo)


# ─── 路由处理函数 ──────────────────────────────────────────────────────────

async def human(request):
    """文本输入（echo/chat 模式），支持 voice/emotion 参数"""
    try:
        params: dict = await request.json()

        sessionid: str = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")

        if params.get('interrupt'):
            avatar_session.flush_talk()

        datainfo = {}
        if params.get('tts'):  # tts 参数透传（voice, emotion 等）
            datainfo['tts'] = params.get('tts')

        if params['type'] == 'echo':
            avatar_session.put_msg_txt(params['text'], datainfo)
        elif params['type'] == 'chat':
            llm_response = request.app.get("llm_response")
            if llm_response:
                asyncio.get_event_loop().run_in_executor(
                    None, llm_response, params['text'], avatar_session, datainfo
                )

        return json_ok()
    except Exception as e:
        logger.exception('human route exception:')
        return json_error(str(e))


async def interrupt_talk(request):
    """打断当前说话"""
    try:
        params = await request.json()
        sessionid = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        avatar_session.flush_talk()
        return json_ok()
    except Exception as e:
        logger.exception('interrupt_talk exception:')
        return json_error(str(e))


async def humanaudio(request):
    """上传音频文件"""
    try:
        form = await request.post()
        sessionid = str(form.get('sessionid', ''))
        fileobj = form["file"]
        filebytes = fileobj.file.read()

        datainfo = {}

        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        # 解码/重采样耗时与音频时长相关，放到默认线程池执行，避免阻塞事件循环；
        # 同一会话串行、跨会话并行
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, _put_audio_file_serialized, avatar_session, filebytes, datainfo)
        return json_ok()
    except Exception as e:
        logger.exception('humanaudio exception:')
        return json_error(str(e))


async def set_audiotype(request):
    """设置自定义状态（动作编排）"""
    try:
        params = await request.json()
        sessionid = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        avatar_session.set_custom_state(params['audiotype'])
        return json_ok()
    except Exception as e:
        logger.exception('set_audiotype exception:')
        return json_error(str(e))


async def record(request):
    """录制控制"""
    try:
        params = await request.json()
        sessionid = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        if params['type'] == 'start_record':
            avatar_session.start_recording()
        elif params['type'] == 'end_record':
            avatar_session.stop_recording()
        return json_ok()
    except Exception as e:
        logger.exception('record exception:')
        return json_error(str(e))


async def is_speaking(request):
    """查询是否正在说话"""
    params = await request.json()
    sessionid = params.get('sessionid', '')
    avatar_session = get_session(request, sessionid)
    if avatar_session is None:
        return json_error("session not found")
    return json_ok(data=avatar_session.is_speaking())


# SSE 心跳间隔（秒）。空闲超过这个时长就往流里写一行注释保活，
# 否则 nginx / 云负载均衡的 idle timeout（常见 60s）会掐断长连接，
# 客户端 EventSource 只能一直重连。
SSE_HEARTBEAT_INTERVAL = 15


async def sse_handler(request):
    """SSE 事件流，推送服务器状态更新到客户端"""
    sessionid = request.query.get('sessionid', '')
    avatar_session = session_manager.get_session(sessionid)
    if avatar_session is None:
        return json_error("session not found")

    response = web.StreamResponse(
        status=200,
        reason='OK',
        headers={
            'Content-Type': 'text/event-stream',
            'Cache-Control': 'no-cache',
            'Connection': 'keep-alive',
            'X-Accel-Buffering': 'no',
            #'Access-Control-Allow-Origin': '*',
        }
    )
    await response.prepare(request)

    msgqueue = queue.Queue()
    avatar_session.add_msgqueue(msgqueue)

    loop = asyncio.get_running_loop()
    last_write = loop.time()
    try:
        while True:
            try:
                msg = msgqueue.get_nowait()
                await response.write(f"data: {msg}\n\n".encode('utf-8'))
                last_write = loop.time()
            except queue.Empty:
                await asyncio.sleep(0.01)
                if loop.time() - last_write >= SSE_HEARTBEAT_INTERVAL:
                    # SSE 注释行：客户端会忽略，仅用于保活
                    await response.write(b": ping\n\n")
                    last_write = loop.time()
    except (asyncio.CancelledError, ConnectionResetError):
        logger.info('SSE connection closed for session: %s', sessionid)
    finally:
        if msgqueue in avatar_session.msgqueues:
            avatar_session.msgqueues.remove(msgqueue)

    return response


async def _start_output_session(params: dict, output: str, starter=None):
    """创建会话、启动 render 线程，可选再执行输出端自有的异步启动逻辑。

    rtmp / virtualcam 没有额外步骤；livekit 需要 ``starter`` 去连房间并拉起
    AvatarRunner。render 线程统一由 ``BaseAvatar.start_render()`` 启动，
    不再由各输出自己起线程。
    """
    params = dict(params or {})
    params['output'] = output            # build_avatar_session 据此选择输出插件
    sessionid = None
    try:
        sessionid = await session_manager.create_session(params)
        avatar_session = session_manager.get_session(sessionid)
        if avatar_session is None:
            raise RuntimeError("Failed to create session")
        avatar_session.start_render()
        if starter is not None:
            await starter(avatar_session)
        return json_ok({'sessionid': sessionid})
    except MaxSessionError as e:
        logger.warning("Rejecting %s: %s", output, e)
        return json_error(str(e))
    except Exception as e:
        if sessionid is not None:
            session_manager.remove_session(sessionid)
        logger.exception('%s start exception:', output)
        return json_error(str(e))


async def livekit(request):
    """LiveKit 连接请求。

    与 /rtmp、/virtualcam 走同一条流程：创建会话 -> 启动 render 线程 ->
    输出端建连（LiveKit 是连房间 + 起 AvatarRunner）。
    """
    try:
        params: dict = await request.json()
    except Exception:
        return json_error("invalid json body")

    api_url = params.get('livekit_ws_url')
    api_token = params.get('livekit_room_token')
    if not api_url or not api_token:
        return json_error("livekit_ws_url and livekit_room_token are required")
    logger.info(f"livekit params: {params}")

    async def starter(avatar_session):
        output = getattr(avatar_session, 'output', None)
        if output is None or not hasattr(output, 'astart'):
            raise RuntimeError("avatar_session output is not livekit")
        await output.astart(api_url, api_token)

    return await _start_output_session(params, 'livekit', starter=starter)


async def rtmp(request):
    """按请求启动 RTMP 推流会话。

    body 中的 ``push_url`` 可选；缺省回退到启动参数 ``--push_url``。
    """
    try:
        params: dict = await request.json()
    except Exception:
        return json_error("invalid json body")

    push_url = str(
        params.get('push_url') or getattr(request.app['opt'], 'push_url', '') or ''
    ).strip()
    if not push_url:
        return json_error("push_url is required")
    if not push_url.lower().startswith(('rtmp://', 'rtmps://')):
        # 启动参数 --push_url 的默认值是 WHIP 地址，直接拿来推 RTMP 只会让
        # 推流器初始化失败，这里提前报错更直观。
        return json_error("push_url must be an rtmp:// or rtmps:// URL")
    params['push_url'] = push_url

    return await _start_output_session(params, 'rtmp')


async def rtcpush(request):
    """按请求启动 RTCPush（WHIP）推流会话。"""
    rtc_manager = request.app.get("rtc_manager")
    if rtc_manager is None:
        return json_error("rtc_manager not initialized")
    try:
        return await rtc_manager.handle_rtcpush(request)
    except Exception as e:
        logger.exception('rtcpush exception:')
        return json_error(str(e))


# 虚拟摄像头只允许一个会话；用锁避免并发请求同时通过"已存在"检查。
_virtualcam_start_lock = asyncio.Lock()


async def virtualcam(request):
    """按请求启动虚拟摄像头会话（同一时间只允许一个）。"""
    try:
        params: dict = await request.json()
    except Exception:
        return json_error("invalid json body")

    async with _virtualcam_start_lock:
        # pyvirtualcam 只能占用一个设备；已有 virtualcam 会话时直接拒绝，
        # 避免第二个会话在后台反复初始化失败却一直挂着。
        for avatar_session in session_manager.sessions.values():
            if avatar_session is None:
                continue
            s_opt = getattr(avatar_session, 'opt', None)
            if getattr(s_opt, 'transport', '') == 'virtualcam':
                return json_error("virtualcam session already running")

        return await _start_output_session(params, 'virtualcam')


async def stop_session(request):
    """停止并移除当前会话（附带关闭网络传输 / LiveKit 房间）"""
    try:
        params = await request.json()
        sessionid = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)

        if avatar_session is not None:
            transport = getattr(avatar_session.opt, 'transport', 'webrtc')
            if transport == 'livekit':
                output = getattr(avatar_session, 'output', None)
                if output is not None and hasattr(output, '_async_stop'):
                    await output._async_stop()
            elif transport in ('webrtc', 'rtcpush'):
                rtc_manager = request.app.get("rtc_manager")
                if rtc_manager is not None:
                    logger.info(f"Stop WebRTC session {sessionid}")
                    await rtc_manager.stop_pc(sessionid)

        # 兜底清理（rtmp / virtualcam 也走这里；重复调用是幂等的）
        session_manager.remove_session(sessionid)
        return json_ok()
    except Exception as e:
        logger.exception('stop_session exception:')
        return json_error(str(e))


async def admin_config(request):
    """Admin: 获取全局配置参数"""
    try:
        opt = request.app.get("opt")
        if opt:
            return json_ok(data={"config": vars(opt)})
        return json_error("Config not found")
    except Exception as e:
        logger.exception('admin_config exception:')
        return json_error(str(e))


async def admin_sessions(request):
    """Admin: 获取活跃的会话及其配置"""
    try:
        sessions_info = []
        for sid, avatar_session in session_manager.sessions.items():
            if avatar_session:
                s_opt = getattr(avatar_session, 'opt', None)
                s_data = {
                    "sessionid": sid,
                    "speaking": avatar_session.is_speaking() if hasattr(avatar_session, 'is_speaking') else False,
                    "recording": getattr(avatar_session, 'recording', False),
                }
                if s_opt:
                    s_data.update({
                        "model": getattr(s_opt, "model", ""),
                        "avatar_id": getattr(s_opt, "avatar_id", ""),
                        "REF_FILE": getattr(s_opt, "REF_FILE", ""),
                        "transport": getattr(s_opt, "transport", ""),
                        "batch_size": getattr(s_opt, "batch_size", 0),
                        "customopt": getattr(s_opt, "customopt", []),
                    })
                sessions_info.append(s_data)
        return json_ok(data={"sessions": sessions_info})
    except Exception as e:
        logger.exception('admin_sessions exception:')
        return json_error(str(e))


# ─── 路由注册 ──────────────────────────────────────────────────────────────

async def index(request):
    """默认首页重定向"""
    opt = request.app.get("opt")
    pagename = 'index.html'
    if opt and opt.transport == 'rtmp':
        pagename = 'rtmpapi.html'
    elif opt and opt.transport == 'rtcpush':
        pagename = 'rtcpushapi.html'
    elif opt and opt.transport == 'virtualcam':
        pagename = 'virtualcam.html'
    raise web.HTTPFound(f'/{pagename}')


def setup_routes(app):
    """注册所有路由到 aiohttp app"""
    app.router.add_get("/", index)
    app.router.add_post("/human", human)
    app.router.add_post("/humanaudio", humanaudio)
    app.router.add_post("/set_audiotype", set_audiotype)
    app.router.add_post("/record", record)
    app.router.add_post("/interrupt_talk", interrupt_talk)
    app.router.add_post("/is_speaking", is_speaking)
    app.router.add_post("/livekit", livekit)
    app.router.add_post("/rtmp", rtmp)
    app.router.add_post("/rtcpush", rtcpush)
    app.router.add_post("/virtualcam", virtualcam)
    app.router.add_post("/stop_session", stop_session)
    app.router.add_get("/api/admin/config", admin_config)
    app.router.add_get("/api/admin/sessions", admin_sessions)
    app.router.add_get('/sse', sse_handler)

    # ── Local ASR endpoint (SenseVoice/FunASR) ── Issue #604 ──
    try:
        from server.asr_server import asr_websocket_handler, is_funasr_available
        if is_funasr_available():
            app.router.add_get("/api/asr", asr_websocket_handler)
            logger.info("[ASR] Local SenseVoice ASR endpoint enabled at /api/asr")
        else:
            logger.info("[ASR] funasr not installed — local ASR endpoint disabled "
                        "(pip install funasr modelscope)")
    except Exception as e:
        logger.warning(f"[ASR] Failed to register ASR endpoint: {e}")

    # 注册 avatar 生成 / 形象管理路由
    setup_avatar_routes(app)

    app.router.add_static('/', path='web')
