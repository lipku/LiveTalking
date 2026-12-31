###############################################################################
#  Output — LiveKit 输出
###############################################################################

import asyncio
import time
import queue
import numpy as np
import cv2
from typing import TYPE_CHECKING, Optional, AsyncIterator
from streamout.base_output import BaseOutput
from registry import register
from utils.logger import logger
from server.session_manager import session_manager

if TYPE_CHECKING:
    from avatars.base_avatar import BaseAvatar

try:
    from livekit import rtc
    from livekit.agents.voice.avatar import VideoGenerator, AudioSegmentEnd
    from livekit.agents.voice.avatar import AvatarOptions, AvatarRunner, DataStreamAudioReceiver
except ImportError as e:
    # 直接抛出清晰的错误：调用方（POST /livekit → build_avatar_session）会把它作为
    # 请求错误返回，而不是留下一个没有 output 的半成品会话。
    raise ImportError(
        "LiveKit SDK not found. Please install livekit-agents to use LiveKitOutput."
    ) from e


class BaseAvatarVideoGenerator(VideoGenerator):
    """适配 livekit-agents AvatarRunner 的 VideoGenerator 实现"""
    def __init__(self, parent_avatar: 'BaseAvatar'):
        self.parent_avatar = parent_avatar
        self._video_queue = queue.Queue(maxsize=100)  # 用于音视频帧的线程安全队列
        # self._audio_queue = queue.Queue(maxsize=100)  # 用于音频帧的线程安全队列
        self._closed = False
        self._remained_stream = np.array([], dtype=np.float32)

        #统计视频帧率用
        self.framecount = 0
        self.lasttime = time.perf_counter()
        self.totaltime = 0

    def get_buffer_size(self) -> int:
        return self._video_queue.qsize()

    async def push_audio(self, frame: 'rtc.AudioFrame | AudioSegmentEnd') -> None:
        """从 AvatarRunner (即房间 Remote Audio Track) 接收到下行音频"""
        if self._closed or not self.parent_avatar:
            return

        if isinstance(frame, rtc.AudioFrame):
            # LiveKit AudioFrame is PCM16. Convert to np.float32 [-1, 1] for parent avatar
            #audio_data = np.frombuffer(frame.data, dtype=np.int16).astype(np.float32) / 32767.0

            # Since BaseAvatar process is synchronous and not thread-safe,
            # we should queue this or call thread-safely if needed.
            # Assuming put_audio_frame is safe enough to be called from the asyncio thread.

            logger.info(f"Received audio frame: {len(frame.data)} bytes, sample_rate={frame.sample_rate}")
            self._remained_stream = self.parent_avatar.put_audio_stream(
                frame.data, True, 16000, self._remained_stream
            )

    def clear_buffer(self) -> None:
        """Called by the runner to clear the av buffer"""
        logger.info("Clearing av buffer...")
        self.parent_avatar.flush_talk()
        while not self._video_queue.empty():
            try:
                self._video_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    async def __aiter__(self) -> AsyncIterator['rtc.VideoFrame | rtc.AudioFrame | AudioSegmentEnd']:
        """源源不断地向 AvatarRunner 吐出渲染好的音视频帧"""
        while not self._closed:
            try:
                #logger.info("Waiting for frame to push to AvatarRunner...")
                frame = self._video_queue.get_nowait()
                if isinstance(frame, rtc.VideoFrame):
                    self.totaltime += (time.perf_counter() - self.lasttime)
                    self.framecount += 1
                    self.lasttime = time.perf_counter()
                    if self.framecount==100:
                        logger.info(f"------actual avg final fps:{self.framecount/self.totaltime:.4f}")
                        self.framecount = 0
                        self.totaltime=0
                # if frame is None:
                #     break
                yield frame

                # for _ in range(2):  # 每个视频帧配对推送2个音频帧（根据实际情况调整）
                #     audio_frame = self._audio_queue.get_nowait()
                #     yield audio_frame

            except queue.Empty:
                await asyncio.sleep(0.005)
                logger.info("No frame to push, waiting...5ms")
            except asyncio.CancelledError:
                break

    def push_av_frame_threadsafe(self, frame: 'rtc.VideoFrame | rtc.AudioFrame'):
        if not self._closed:
            #logger.info(f"Pushing frame to AvatarRunner: {type(frame).__name__}")
            self._video_queue.put(frame)

    # def push_audio_frame_threadsafe(self, frame: 'rtc.AudioFrame | AudioSegmentEnd'):
    #     if not self._closed:
    #         #logger.info(f"Pushing frame to AvatarRunner: {type(frame).__name__}")
    #         self._audio_queue.put(frame)

    def close_threadsafe(self):
        self._closed = True
        while not self._video_queue.empty():
            item = self._video_queue.get_nowait()
            del item
        # while not self._audio_queue.empty():
        #     item = self._audio_queue.get_nowait()
        #     del item
        #self._queue.put(None)


@register("streamout", "livekit")
class LiveKitOutput(BaseOutput):
    """
    LiveKit 输出模式。
    基于 livekit-agents SDK 的 AvatarRunner。
    支持全双工语音/视频对讲。
    """

    def __init__(self, opt=None, parent: Optional['BaseAvatar'] = None, **kwargs):
        super().__init__(opt, parent)
        self._room = None
        self._runner = None
        self._generator = None
        self._audio_recv = None

        self.width = getattr(opt, 'W', 450)
        self.height = getattr(opt, 'H', 450)
        self.fps = getattr(opt, 'fps', 25)

        self._loop = None
        self._closing = False

    async def astart(self, api_url: str, api_token: str):
        #from livekit import rtc
        self._loop = asyncio.get_running_loop()

        self._room = rtc.Room()
        await self._room.connect(api_url, api_token)
        logger.info("LiveKit room connected")

        # stop when disconnect from the room or the agent disconnects
        @self._room.on("participant_disconnected")
        def _on_participant_disconnected(participant: rtc.RemoteParticipant):
            if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_AGENT:
                logger.info(f"Agent {participant.identity} disconnected, stopping worker")
                asyncio.create_task(self._async_stop())
                #should_stop.set()

        @self._room.on("disconnected")
        def _on_disconnected():
            logger.info("Room disconnected, stopping worker")
            asyncio.create_task(self._async_stop())
            #should_stop.set()

        # 初始化 Generator 适配器
        self._generator = BaseAvatarVideoGenerator(self.parent)

        # 初始化 AudioReceiver
        self._audio_recv = DataStreamAudioReceiver(self._room)

        # render 线程由 API 层的 BaseAvatar.start_render() 统一启动（与 rtmp/virtualcam
        # 一致），本输出只负责房间连接和 AvatarRunner，不再自己起线程。

        # 组装 Runner
        options = AvatarOptions(
            video_width=self.width,
            video_height=self.height,
            video_fps=self.fps,
            audio_sample_rate=self.parent.sample_rate if self.parent else 16000,
            audio_channels=1
        )

        self._runner = AvatarRunner(
            room=self._room,
            audio_recv=self._audio_recv,
            video_gen=self._generator,
            options=options,
        )

        await self._runner.start()
        logger.info(f"LiveKit AvatarRunner started,fps={self.fps}")
        # # run until stopped or the runner is complete/failed
        # tasks = [
        #     asyncio.create_task(self._runner.wait_for_complete()),
        #     #asyncio.create_task(should_stop.wait()),
        # ]
        # await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)


    def start(self, api_url: str = None, api_token: str = None) -> None:
        """从外界同步调用的接口（如果必须保持接口结构，通常 LiveKit 建议用 astart）"""
        pass

    def push_video_frame(self, frame) -> None:
        """推送视频帧到 LiveKit"""
        if self._generator and isinstance(frame, np.ndarray):
            # Convert OpenCV BGR to RGBA for LiveKit VideoFrame
            rgba_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
            # Create generic VideoFrame from bytes
            rtc_frame = rtc.VideoFrame(
                width=rgba_frame.shape[1],
                height=rgba_frame.shape[0],
                type=rtc.VideoBufferType.RGBA,
                data=rgba_frame.tobytes()
            )
            self._generator.push_av_frame_threadsafe(rtc_frame)

    def push_audio_frame(self, frame, eventpoint=None) -> None:
        """推送音频帧到 LiveKit"""
        if self._generator and isinstance(frame, np.ndarray):
            # Normally from pipeline: int16 [-32768, 32767]
            # if frame.dtype == np.float32:
            #     frame = (frame * 32767).astype(np.int16)

            #logger.info(f"Received audio frame to push: {frame.nbytes} bytes, dtype={frame.dtype}, shape={frame.shape},len={len(frame)}")
            sample_rate = self.parent.sample_rate if self.parent else 16000
            rtc_frame = rtc.AudioFrame(
                data=frame.tobytes(),
                sample_rate=sample_rate,
                num_channels=1,
                samples_per_channel=len(frame)
            )
            self._generator.push_av_frame_threadsafe(rtc_frame)
            self.parent.notify(eventpoint)

    async def _async_stop(self):
        """关闭房间 / AvatarRunner，并请求 render 线程退出。

        与 rtmp/virtualcam 一致：render 线程由 ``BaseAvatar.start_render()`` 启动，
        停止时只置 ``parent.stop()`` 的退出事件，**不在事件循环里 join render**
        （join 会冻住整个 aiohttp 服务，见 server/webrtc.py 的说明）。
        """
        if self._closing:
            return
        self._closing = True

        try:
            if self._generator:
                self._generator.close_threadsafe()
            if self._runner:
                await self._runner.aclose()
            if self._room:
                await self._room.disconnect()
        except Exception:      # noqa: BLE001 - 收尾失败也要保证会话被移除
            logger.exception("LiveKit output cleanup failed")
        finally:
            if self.parent is not None:
                self.parent.stop()
                session_manager.remove_session(self.parent.sessionid)
            logger.info("LiveKit output stopped")

    def stop(self) -> None:
        """render 退出时由 ``process_frames`` 调用；把房间/runner 的异步收尾丢回事件循环。

        ``_async_stop`` 自己会先置 ``_closing`` 再调 ``parent.stop()``，因此这里被
        递归触发时会直接返回，不会重复收尾。
        """
        if self._closing or self._loop is None or not self._loop.is_running():
            return
        asyncio.run_coroutine_threadsafe(self._async_stop(), self._loop)
        logger.info("LiveKit output close requested")

    def get_buffer_size(self) -> int:
        if self._generator:
            return self._generator.get_buffer_size()/3  # 视频帧和音频帧比例大约是1:2，除以3得到大概的视频帧数量
        return 0
