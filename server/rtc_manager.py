###############################################################################
#  WebRTC 连接管理 + RTC 音频/视频接收
###############################################################################

import json
import asyncio
import random
import copy
from typing import Dict, Optional
import queue

from aiohttp import web
from aiortc import RTCPeerConnection, RTCSessionDescription, RTCIceServer, RTCConfiguration
from aiortc.rtcrtpsender import RTCRtpSender

from utils.logger import logger


# def _rand_session_id(n: int = 6) -> int:
#     """生成 N 位随机 session ID"""
#     return random.randint(10 ** (n - 1), 10 ** n - 1)


from server.session_manager import session_manager
from server.session_manager import MaxSessionError

class RTCManager:
    """
    WebRTC 连接管理器。

    管理 PeerConnection 生命周期、音视频轨道收发、DataChannel。
    """

    def __init__(self, opt):
        """
        Args:
            opt: 全局配置
        """
        self.opt = opt
        self.pcs: Dict[str, RTCPeerConnection] = {}
        # 每个会话的播放器（它持有 render 线程和退出事件）。关连接时**必须**显式停它，
        # 否则 pc.close() 之后 render 线程不会退出（见 HumanPlayer.stop 的说明）。
        self.players: Dict[str, object] = {}

    async def _close_session(self, sessionid: str, reason: str = ''):
        """统一关闭路径：停 render 线程 -> 关 PeerConnection -> 移出会话表。

        顺序很重要：``HumanPlayer.stop()`` 置退出事件后，render 线程会自己退出；
        所以先停它再清会话。整个流程对重复调用是幂等的（dict.pop 拿不到就跳过）。
        """
        if reason:
            logger.info("Closing session %s (%s)", sessionid, reason)
        player = self.players.pop(sessionid, None)
        if player is not None:
            # 本分支的 HumanPlayer 没有对外的 stop()，会话收尾靠下面 remove_session →
            # BaseAvatar.stop() 置 render 的退出事件（render 退出时自己 join 子线程）。
            # 若播放器将来提供 stop()（或复用 HumanPlayer.stop），这里会自动用上。
            stop = getattr(player, 'stop', None)
            if callable(stop):
                try:
                    stop()
                except Exception:
                    logger.exception("player.stop failed for session %s", sessionid)
        pc = self.pcs.pop(sessionid, None)
        if pc is not None:
            try:
                await pc.close()
            except Exception:
                logger.exception("pc.close failed for session %s", sessionid)
        session_manager.remove_session(sessionid)

    async def _create_pc_and_answer(self, avatar_session, sessionid, offer):
        """创建 PeerConnection、添加轨道、SDP 交换，返回已完成 answer 的 pc"""
        # stun 为空时传空列表（禁用 STUN），否则传入指定 STUN
        ice_servers = [RTCIceServer(urls=self.opt.stun)] if self.opt.stun else []
        pc = RTCPeerConnection(
            configuration=RTCConfiguration(iceServers=ice_servers)
        )
        self.pcs[sessionid] = pc

        @pc.on("connectionstatechange")
        async def on_connectionstatechange():
            logger.info("Connection state is %s", pc.connectionState)
            if pc.connectionState in ("failed", "closed"):
                await self._close_session(sessionid, 'connection %s' % pc.connectionState)

        # 添加发送轨道
        from server.webrtc import HumanPlayer
        player = HumanPlayer(avatar_session)
        self.players[sessionid] = player
        pc.addTrack(player.audio)
        pc.addTrack(player.video)

        # 设置编解码器偏好
        capabilities = RTCRtpSender.getCapabilities("video")
        preferences = list(filter(lambda x: x.name == "H264", capabilities.codecs))
        preferences += list(filter(lambda x: x.name == "VP8", capabilities.codecs))
        preferences += list(filter(lambda x: x.name == "rtx", capabilities.codecs))
        transceiver = pc.getTransceivers()[1]
        transceiver.setCodecPreferences(preferences)

        # DataChannel（推送字幕等消息）
        self._setup_datachannel(pc, avatar_session)

        await pc.setRemoteDescription(offer)
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        return pc

    async def handle_offer(self, request):
        """处理 WebRTC offer 信令"""
        params = await request.json()
        offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])

        try:
            sessionid = await session_manager.create_session(params)
        except MaxSessionError as e:
            logger.warning("Rejecting offer: %s", e)
            return web.Response(
                content_type="application/json",
                text=json.dumps({"code": -1, "msg": str(e)}),
            )
        logger.info('offer sessionid=%s', sessionid)

        try:
            pc = await self._create_pc_and_answer(
                session_manager.get_session(sessionid), sessionid, offer
            )
        except Exception:
            # 会话已经建好了（形象数据也加载了），这里失败必须回收，否则它会一直挂在
            # session_manager 里、render 线程也从没启动过
            logger.exception('failed to set up webrtc for session %s', sessionid)
            await self._close_session(sessionid, 'offer setup failed')
            raise

        return web.Response(
            content_type="application/json",
            text=json.dumps({
                "sdp": pc.localDescription.sdp,
                "type": pc.localDescription.type,
                "sessionid": sessionid,
            }),
        )

    def _setup_datachannel(self, pc, avatar_session):
        """设置 DataChannel：把 avatar_session 的消息队列推送到客户端"""
        async def send_msg(channel, msgqueue):
            try:
                while True:
                    try:
                        msg = msgqueue.get_nowait()
                        channel.send(msg)
                    except queue.Empty:
                        await asyncio.sleep(0.01)
            except asyncio.CancelledError:
                logger.info('send_msg was cancelled')
            finally:
                logger.info('datachannel close')

        @pc.on("datachannel")
        async def on_datachannel(channel):
            logger.info("datachannel open: %s", channel.label)
            msgqueue = queue.Queue()
            avatar_session.add_msgqueue(msgqueue)
            task = asyncio.ensure_future(send_msg(channel, msgqueue))

            @channel.on("close")
            async def on_close():
                task.cancel()
                if msgqueue in avatar_session.msgqueues:
                    avatar_session.msgqueues.remove(msgqueue)

            @channel.on("message")
            async def on_message(message):
                if isinstance(message, str) and message.startswith("ping"):
                    channel.send("pong" + message[4:])

    async def handle_whep(self, request):
        """
        处理 WHEP 信令（WebRTC HTTP Egress Protocol）

        - 请求 body 为裸 SDP offer（Content-Type: application/sdp）
        - 扩展参数通过 query string 传入（avatar, tts, tts_server 等）
        - 返回 SDP answer（Content-Type: application/sdp）
        - sessionid 通过 X-Session-ID 响应头返回
        """
        params = dict(request.query)
        # 客户端可通过 query param 自定义 sessionid，不传则自动生成
        client_sid = params.pop("sessionid", None)

        offer_sdp = await request.text()
        offer = RTCSessionDescription(sdp=offer_sdp, type="offer")

        try:
            sessionid = await session_manager.create_session(params, sessionid=client_sid)
        except MaxSessionError as e:
            logger.warning("Rejecting whep: %s", e)
            return web.Response(
                status=503,
                content_type="text/plain",
                text=str(e),
            )
        logger.info("whep sessionid=%s", sessionid)

        try:
            pc = await self._create_pc_and_answer(
                session_manager.get_session(sessionid), sessionid, offer
            )
        except Exception:
            logger.exception('failed to set up webrtc for session %s', sessionid)
            await self._close_session(sessionid, 'whep setup failed')
            raise

        return web.Response(
            status=201,
            content_type="application/sdp",
            text=pc.localDescription.sdp,
            headers={"X-Session-ID": sessionid},
        )

    async def handle_rtcpush(self, request):
        """处理 RTCPush 启动请求：创建会话并主动向 WHIP 地址推流。

        body 中的 ``push_url`` 可选；缺省回退到启动参数 ``--push_url``。
        """
        params = await request.json()
        params['output'] = 'rtcpush'

        push_url = str(
            params.get('push_url') or getattr(self.opt, 'push_url', '') or ''
        ).strip()
        if not push_url:
            return web.Response(
                content_type="application/json",
                text=json.dumps({"code": -1, "msg": "push_url is required"}),
            )
        if not push_url.lower().startswith(('http://', 'https://')):
            return web.Response(
                content_type="application/json",
                text=json.dumps({
                    "code": -1,
                    "msg": "push_url must be an http(s) WHIP URL",
                }),
            )

        sessionid = None
        try:
            sessionid = await session_manager.create_session(params)
        except MaxSessionError as e:
            logger.warning("Rejecting rtcpush: %s", e)
            return web.Response(
                content_type="application/json",
                text=json.dumps({"code": -1, "msg": str(e)}),
            )

        try:
            await self._start_rtcpush(push_url, sessionid)
        except Exception as e:
            # 会话已经建好（形象数据也加载了），推流失败必须回收
            logger.exception('failed to start rtcpush for session %s', sessionid)
            await self._close_session(sessionid, 'rtcpush setup failed')
            return web.Response(
                content_type="application/json",
                text=json.dumps({"code": -1, "msg": str(e)}),
            )

        return web.Response(
            content_type="application/json",
            text=json.dumps({
                "code": 0,
                "msg": "ok",
                "data": {"sessionid": sessionid},
            }),
        )

    async def _start_rtcpush(self, push_url: str, sessionid: str):
        """为已创建的会话建立 PeerConnection，并通过 WHIP 与推流服务器交换 SDP。"""
        import aiohttp

        avatar_session = session_manager.get_session(sessionid)
        if avatar_session is None:
            raise RuntimeError("Failed to create session")

        pc = RTCPeerConnection()
        self.pcs[sessionid] = pc

        @pc.on("connectionstatechange")
        async def on_connectionstatechange():
            logger.info("Connection state is %s", pc.connectionState)
            if pc.connectionState in ("failed", "closed"):
                await self._close_session(
                    sessionid, 'rtcpush connection %s' % pc.connectionState
                )

        # 与 handle_offer 一致：WHIP 端接受 SDP 却从不建连时，避免会话永久占用。
        async def connection_watchdog():
            await asyncio.sleep(60)
            if pc.connectionState not in ("connected", "closed", "failed"):
                logger.warning(
                    "RTCPush connection timeout for session %s, current state: %s. Force closing.",
                    sessionid, pc.connectionState,
                )
                await self._close_session(sessionid, 'rtcpush watchdog timeout')

        asyncio.create_task(connection_watchdog())

        from server.webrtc import HumanPlayer
        player = HumanPlayer(avatar_session)
        self.players[sessionid] = player
        pc.addTrack(player.audio)
        pc.addTrack(player.video)

        await pc.setLocalDescription(await pc.createOffer())

        async with aiohttp.ClientSession() as session:
            async with session.post(push_url, data=pc.localDescription.sdp) as response:
                answer_sdp = await response.text()
                if response.status >= 400:
                    raise RuntimeError(
                        f"rtcpush endpoint returned HTTP {response.status}: "
                        f"{answer_sdp[:200]}"
                    )

        await pc.setRemoteDescription(
            RTCSessionDescription(sdp=answer_sdp, type='answer')
        )

    async def stop_pc(self, sessionid: str):
        """强制关闭特定会话（PeerConnection + render 线程 + 会话表）"""
        if sessionid in self.pcs or sessionid in self.players:
            logger.info(f"Force closing PC for sessionid={sessionid}")
        await self._close_session(sessionid, 'stop_pc')

    async def shutdown(self):
        """关闭所有会话与 PeerConnection（含 render 线程）"""
        sessionids = set(self.pcs) | set(self.players) | set(session_manager.sessions)
        for sessionid in list(sessionids):
            await self._close_session(sessionid, 'shutdown')
        self.pcs.clear()
        self.players.clear()
