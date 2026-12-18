###############################################################################
#  Output — Virtual Camera Output
###############################################################################

import queue
import threading
import time

import numpy as np
from streamout.base_output import BaseOutput
from registry import register
from utils.logger import logger
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from avatars.base_avatar import BaseAvatar


@register("streamout", "virtualcam")
class VirtualCamOutput(BaseOutput):
    """Virtual camera output mode — outputs to a virtual camera via pyvirtualcam

    Video sending is driven by an independent thread at a fixed cadence:
    - push_video_frame only enqueues frames without blocking inference/render threads;
    - The sender thread emits one frame every 1/fps seconds, repeating the last frame when no
      new frame is available so consumers (OBS/Zoom/WeChat, etc.) receive steady intervals without jitter;
    - When falling behind, it realigns the cadence instead of bursting catch-up frames.
    """

    MAX_VIDEO_QUEUE = 50  # Video frame queue cap; normally throttled via get_buffer_size to avoid backlog

    def __init__(self, opt=None, parent: Optional['BaseAvatar'] = None, **kwargs):
        super().__init__(opt, parent)
        self.width = getattr(opt, 'W', 450)
        self.height = getattr(opt, 'H', 450)
        self.fps = getattr(opt, 'fps', 25)
        self.audio_output_device = getattr(opt, 'audio_output_device', None)
        self._cam = None
        self._video_queue = None
        self._video_thread = None
        self._last_frame_rgb = None
        self._audio_queue = None
        self._audio_thread = None
        self._quit_event = None

        # Video FPS statistics (actual output FPS on sender side)
        self.framecount = 0
        self.lasttime = time.perf_counter()
        self.totaltime = 0
        # Actual pipeline production FPS (frames entering the output)
        self.src_framecount = 0
        self.src_lasttime = time.perf_counter()
        self.src_totaltime = 0

    def _play_audio_loop(self):
        import pyaudio
        p = pyaudio.PyAudio()

        # Use user-specified device index, or auto-select default device
        if self.audio_output_device is not None:
            output_device_index = self.audio_output_device
            try:
                device_info = p.get_device_info_by_index(output_device_index)
                logger.info(f"[VirtualCam Audio] Using specified device: {device_info['name']} (index {output_device_index})")
            except:
                logger.warning(f"[VirtualCam Audio] Device index {output_device_index} not found, using default")
                output_device_index = None
        else:
            # Get default output device
            try:
                default_output_info = p.get_default_output_device_info()
                output_device_index = default_output_info['index']
                logger.info(f"[VirtualCam Audio] Using default output device: {default_output_info['name']} (index {output_device_index})")
            except:
                # If default device cannot be retrieved, pass None to let PyAudio auto-select
                output_device_index = None
                logger.warning("[VirtualCam Audio] Cannot get default output device, using system default")

        stream = p.open(
            rate=16000,
            channels=1,
            format=8,
            output=True,
            output_device_index=output_device_index,
        )
        stream.start_stream()
        while not self._quit_event.is_set():
            try:
                data = self._audio_queue.get(block=True, timeout=1)
                stream.write(data)
            except queue.Empty:
                continue
        stream.close()
        p.terminate()

    def _init_cam(self, frame):
        import pyvirtualcam
        self.height, self.width = frame.shape[:2]
        self._cam = pyvirtualcam.Camera(
            width=self.width,
            height=self.height,
            fps=self.fps,
        )
        logger.info(f"VirtualCam output started: {self._cam.device} with resolution {self.width}x{self.height}")

    def _video_loop(self):
        interval = 1.0 / self.fps if self.fps > 0 else 0.04
        next_t = time.perf_counter()
        self.lasttime = time.perf_counter()
        while not self._quit_event.is_set():
            # Fetch next frame; reuse last frame if none available to maintain steady output cadence
            try:
                frame = self._video_queue.get_nowait()
            except queue.Empty:
                frame = None

            if frame is not None:
                if self._cam is None:
                    try:
                        self._init_cam(frame)
                    except Exception as e:
                        logger.error(f"[VirtualCam] init failed: {e}")
                        break
                # pyvirtualcam expects RGB format, while cv2 renders BGR, so convert it
                self._last_frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            if self._last_frame_rgb is None:  # First frame has not arrived yet
                if self._quit_event.wait(0.005):
                    break
                continue

            while time.perf_counter() < next_t:
                if self._quit_event.wait(next_t - time.perf_counter()):
                    break
            if self._quit_event.is_set():
                break
            try:
                self._cam.send(self._last_frame_rgb)
            except Exception as e:
                logger.error(f"[VirtualCam] send failed: {e}")
                break

            # Include repeated frames to reflect actual virtual camera output FPS
            self.totaltime += (time.perf_counter() - self.lasttime)
            self.framecount += 1
            self.lasttime = time.perf_counter()
            if self.framecount == 100:
                logger.info(f"------actual avg final fps:{self.framecount/self.totaltime:.4f}")
                self.framecount = 0
                self.totaltime = 0

            next_t += interval
            # Realign cadence when falling behind due to thread stalls to avoid burst catch-up frames
            if time.perf_counter() - next_t > interval:
                next_t = time.perf_counter() + interval
        if self._cam is not None:
            self._cam.close()
            self._cam = None

    def start(self) -> None:
        """Start virtual camera video/audio sender threads; camera initializes upon receiving the first frame"""
        try:
            import pyvirtualcam
        except ImportError:
            logger.error("pyvirtualcam not installed. pip install pyvirtualcam")
            raise

        self._quit_event = threading.Event()
        self._video_queue = queue.Queue(maxsize=self.MAX_VIDEO_QUEUE)
        self._last_frame_rgb = None
        self.src_lasttime = time.perf_counter()
        self._video_thread = threading.Thread(target=self._video_loop, daemon=True, name="virtualcam_video")
        self._video_thread.start()

        # Start PyAudio playback thread
        self._audio_queue = queue.Queue(maxsize=3000)
        self._audio_thread = threading.Thread(target=self._play_audio_loop, daemon=True, name="pyaudio_stream")
        self._audio_thread.start()

    def push_video_frame(self, frame) -> None:
        if not isinstance(frame, np.ndarray) or self._video_queue is None:
            return

        # Track actual pipeline production FPS (distinct from sender output FPS, which repeats frames when starved)
        self.src_totaltime += (time.perf_counter() - self.src_lasttime)
        self.src_framecount += 1
        self.src_lasttime = time.perf_counter()
        if self.src_framecount == 100:
            logger.info(f"------actual avg pipeline fps:{self.src_framecount/self.src_totaltime:.4f}")
            self.src_framecount = 0
            self.src_totaltime = 0

        try:
            self._video_queue.put_nowait(frame)
        except queue.Full:
            # Output consumer stalled (e.g., virtual camera backend hung): drop oldest frame so engine never blocks
            try:
                self._video_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._video_queue.put_nowait(frame)
            except queue.Full:
                pass

    def push_audio_frame(self, frame, eventpoint=None) -> None:
        if self._audio_queue:
            self._audio_queue.put(frame.tobytes())
            self.parent.notify(eventpoint)

    def get_buffer_size(self) -> int:
        # Used by render thread for throttling so the pipeline does not outpace playback and accumulate A/V latency
        return self._video_queue.qsize() if self._video_queue else 0

    def stop(self) -> None:
        if self._quit_event:
            self._quit_event.set()
        if self._video_thread:
            self._video_thread.join(timeout=2)
            self._video_thread = None
        if self._audio_thread:
            self._audio_thread.join(timeout=2)
            self._audio_thread = None
        if self._cam is not None:  # Fallback close if sender thread exited abnormally
            try:
                self._cam.close()
            except Exception:
                pass
            self._cam = None
        logger.info("VirtualCam output stopped")
