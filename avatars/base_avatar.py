###############################################################################
#  Copyright (C) 2024 LiveTalking@lipku https://github.com/lipku/LiveTalking
#  email: lipku@foxmail.com
# 
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#  
#       http://www.apache.org/licenses/LICENSE-2.0
# 
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
###############################################################################
#
#  Avatar Base Class — merged from basereal.py, integrated into Async Pipeline
#

import math
from numpy.typing import NDArray
import torch
import numpy as np
import subprocess
import os
import time
import cv2
import glob
import pickle
import resampy
import queue
from queue import Queue
from threading import Thread, Event
from io import BytesIO
import soundfile as sf
import asyncio
from enum import Enum
import json
import importlib
import registry

import torch.multiprocessing as mp
from dataclasses import dataclass, field

from av import AudioFrame, VideoFrame
from fractions import Fraction

from utils.logger import logger
from utils.image import read_imgs,mirror_index

# class State(Enum):
#     INIT=0
#     WAIT=1
#     QUESTION=2
#     ANSWER=3

@dataclass
class AudioFrameData:
    data: NDArray[np.float32]
    type: int = 0  # Default value
    userdata: dict = field(default_factory=dict)

class BaseAvatar:
    def __init__(self, opt):
        self.opt = opt
        self.sample_rate = 16000
        self.chunk = self.sample_rate // (opt.fps*2) # 320 samples per chunk (20ms)
        self.sessionid = self.opt.sessionid

        self.speaking = False
        self.recording = False
        self._record_video_pipe = None
        self._record_audio_pipe = None
        self.width = self.height = 0

        self.custom_audiotype = 0 # 0: normal, 1: silence, >1: custom action
        self._action_has_spoken = False
        self.custom_img_cycle = {}
        self.custom_face_cycle = {}
        self.custom_coord_cycle = {}
        self.custom_audio_cycle = {}
        self.custom_audio_index = {}
        self.custom_has_audio = {}
        self.custom_index = {}
        self.msgqueues = []
        # self.custom_opt = {}
        self.__loadcustom()

        self.batch_size = opt.batch_size
        self.res_frame_queue = Queue(self.batch_size*2)
        self.render_event = Event()

        _tts_modules = {
            'edgetts': 'tts.edge',
            'pipertts': 'tts.piper',
            'vieneutts': 'tts.vieneu',
            'vieneu': 'tts.vieneu',
            'gpt-sovits': 'tts.sovits',
            'xtts': 'tts.xtts',
            # 'cosyvoice': 'tts.cosyvoice',
            # 'fishtts': 'tts.fish',
            'tencent': 'tts.tencent',
            'doubao': 'tts.doubao',
            # 'indextts2': 'tts.indextts2',
            'azuretts': 'tts.azure',
            'qwentts': 'tts.qwentts',
            'omnitts': 'tts.omnitts'
        }

        if opt.tts in _tts_modules:
            importlib.import_module(_tts_modules[opt.tts])
            self.tts = registry.create("tts", opt.tts, opt=opt, parent=self)
        else:
            logger.error(f"TTS module {opt.tts} not found.")

        _output_modules = {
            'webrtc': 'streamout.webrtc',
            'rtcpush': 'streamout.webrtc',
            'rtmp': 'streamout.rtmp',
            'virtualcam': 'streamout.virtualcam'
        }

        # Initialize Output module
        if opt.transport in _output_modules:
            try:
                importlib.import_module(_output_modules[opt.transport])
                self.output = registry.create("streamout", opt.transport, opt=opt, parent=self)
            except ModuleNotFoundError:
                logger.error(f"Output transport module {_output_modules[opt.transport]} not found.")
        else:
            logger.error(f"Output transport {opt.transport} not found in map.")

    # If the system is not using pipeline, or for backward compatibility with the original ttsreal.py
    def put_msg_txt(self, msg, datainfo:dict={}):
        if hasattr(self, 'tts'):
            self.tts.put_msg_txt(msg, datainfo)
    
    def put_audio_frame(self, audio_chunk:NDArray[np.float32], datainfo:dict={}): # 16khz 20ms pcm
        if hasattr(self, 'asr'):
            self.asr.put_audio_frame(audio_chunk, datainfo)

    def put_audio_file(self, filebyte, datainfo:dict={}): 
        input_stream = BytesIO(filebyte)
        stream = self.__create_bytes_stream(input_stream)
        streamlen = stream.shape[0]
        idx = 0
        first = True
        while streamlen >= self.chunk:
            eventpoint = {}
            if first:
                eventpoint = {'status': 'start'}
                first = False
            if streamlen - self.chunk < self.chunk:
                eventpoint = {'status': 'end'}
            eventpoint.update(**datainfo) 
            self.put_audio_frame(stream[idx:idx+self.chunk], eventpoint)
            streamlen -= self.chunk
            idx += self.chunk

    def put_audio_filepath(self, filepath, datainfo:dict={}): 
        stream = self.__create_bytes_stream(filepath)
        streamlen = stream.shape[0]
        idx = 0
        first = True
        while streamlen >= self.chunk:
            eventpoint = {}
            if first:
                eventpoint = {'status': 'start'}
                first = False
            if streamlen - self.chunk < self.chunk:
                eventpoint = {'status': 'end'}
            eventpoint.update(**datainfo) 
            self.put_audio_frame(stream[idx:idx+self.chunk], eventpoint)
            streamlen -= self.chunk
            idx += self.chunk
    
    def __create_bytes_stream(self, byte_stream):
        stream, sample_rate = sf.read(byte_stream) # [T*sample_rate,] float64
        logger.info(f'[INFO]put audio stream {sample_rate}: {stream.shape}')
        stream = stream.astype(np.float32)

        if stream.ndim > 1:
            logger.info(f'[WARN] audio has {stream.shape[1]} channels, only use the first.')
            stream = stream[:, 0]
    
        if sample_rate != self.sample_rate and stream.shape[0] > 0:
            logger.info(f'[WARN] audio sample rate is {sample_rate}, resampling into {self.sample_rate}.')
            stream = resampy.resample(x=stream, sr_orig=sample_rate, sr_new=self.sample_rate)

        return stream

    def flush_talk(self):
        if hasattr(self, 'tts') and hasattr(self.tts, 'flush_talk'):
            self.tts.flush_talk()
        if hasattr(self, 'asr') and hasattr(self.asr, 'flush_talk'):
            self.asr.flush_talk()
        self.custom_audiotype = 0
        self._action_has_spoken = False

    # def flush(self):
    #     self.flush_talk()

    def is_speaking(self) -> bool:
        return self.speaking
    
    def load_custom_action(self, item: dict):
        """Load or hot-reload a single custom action entry into memory."""
        logger.info(item)
        input_img_list = glob.glob(os.path.join(item['imgpath'], '*.[jpJP][pnPN]*[gG]'))
        input_img_list = sorted(input_img_list, key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
        if not input_img_list:
            logger.warning(f"No images found for custom action audiotype={item.get('audiotype')} in {item.get('imgpath')}")
            return
        atype = int(item['audiotype'])
        self.custom_img_cycle[atype] = read_imgs(input_img_list)
        if item.get('audiopath') and os.path.isfile(item['audiopath']):
            audio_arr, sample_rate = sf.read(item['audiopath'], dtype='float32')
            if audio_arr.ndim > 1:
                audio_arr = audio_arr[:, 0]
            self.custom_audio_cycle[atype] = audio_arr
            self.custom_audio_index[atype] = 0
            self.custom_has_audio[atype] = bool(audio_arr.size > 0 and np.max(np.abs(audio_arr)) > 1e-4)
        else:
            self.custom_has_audio[atype] = False
        self.custom_index[atype] = 0
        if not hasattr(self, 'custom_voice_text'):
            self.custom_voice_text = {}
        self.custom_voice_text[atype] = (item.get('voice_text') or '').strip()

        # Load optional face_imgs + coords.pkl for speak-while-acting lip-sync
        face_imgs_dir = os.path.join(item['imgpath'], 'face_imgs')
        coords_path = os.path.join(item['imgpath'], 'coords.pkl')
        self.custom_face_cycle.pop(atype, None)
        self.custom_coord_cycle.pop(atype, None)
        if os.path.isdir(face_imgs_dir) and os.path.isfile(coords_path):
            try:
                face_list = glob.glob(os.path.join(face_imgs_dir, '*.[jpJP][pnPN]*[gG]'))
                face_list = sorted(face_list, key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
                with open(coords_path, 'rb') as f:
                    coords = pickle.load(f)
                if len(face_list) == len(self.custom_img_cycle[atype]) and len(coords) == len(self.custom_img_cycle[atype]):
                    self.custom_face_cycle[atype] = read_imgs(face_list)
                    self.custom_coord_cycle[atype] = coords
                    logger.info(f"Loaded lip-sync face data for custom action audiotype={atype} ({len(coords)} frames)")
                else:
                    logger.warning(
                        f"Face/coord count mismatch for audiotype={atype}: "
                        f"imgs={len(self.custom_img_cycle[atype])}, faces={len(face_list)}, coords={len(coords)}"
                    )
            except Exception as e:
                logger.warning(f"Failed to load face data for custom action audiotype={atype}: {e}")

    def __loadcustom(self):
        if not hasattr(self.opt, 'customopt') or not self.opt.customopt:
            return
        for item in self.opt.customopt:
            self.load_custom_action(item)

    def init_customindex(self):
        self.custom_audiotype = 0
        for key in self.custom_audio_index:
            self.custom_audio_index[key] = 0
        for key in self.custom_index:
            self.custom_index[key] = 0

    def add_msgqueue(self, msgqueue):
        self.msgqueues.append(msgqueue)

    def send_msg(self, msg):
        for q in self.msgqueues:
            q.put(msg)

    def notify(self, eventpoint:dict):
        if eventpoint and eventpoint.get('status'):
            logger.info("notify:%s", eventpoint)
            self.send_msg(json.dumps(eventpoint))

    def start_recording(self):
        if self.recording:
            return
        command = ['ffmpeg',
                    '-y', '-an',
                    '-f', 'rawvideo',
                    '-vcodec','rawvideo',
                    '-pix_fmt', 'bgr24',
                    '-s', "{}x{}".format(self.width, self.height),
                    '-r', str(25),
                    '-i', '-',
                    '-pix_fmt', 'yuv420p', 
                    '-vcodec', "h264",
                    f'temp{self.opt.sessionid}.mp4']
        self._record_video_pipe = subprocess.Popen(command, shell=False, stdin=subprocess.PIPE)

        acommand = ['ffmpeg',
                    '-y', '-vn',
                    '-f', 's16le',
                    '-ac', '1',
                    '-ar', '16000',
                    '-i', '-',
                    '-acodec', 'aac',
                    f'temp{self.opt.sessionid}.aac']
        self._record_audio_pipe = subprocess.Popen(acommand, shell=False, stdin=subprocess.PIPE)

        self.recording = True
    
    def record_video_data(self, image):
        if self.width == 0:
            self.height, self.width, _ = image.shape
        if self.recording:
            self._record_video_pipe.stdin.write(image.tobytes()) #tostring()

    def record_audio_data(self, frame):
        if self.recording:
            self._record_audio_pipe.stdin.write(frame.tobytes())
		
    def stop_recording(self):
        if not self.recording:
            return
        self.recording = False 
        self._record_video_pipe.stdin.close()
        self._record_video_pipe.wait()
        self._record_audio_pipe.stdin.close()
        self._record_audio_pipe.wait()
        
        record_path = os.path.join('data', 'record')
        os.makedirs(record_path, exist_ok=True)
        output_file = os.path.join(record_path, f"{self.opt.sessionid}.mp4")
        
        temp_aac = f"temp{self.opt.sessionid}.aac"
        temp_mp4 = f"temp{self.opt.sessionid}.mp4"
        
        cmd_combine_audio = f"ffmpeg -y -i {temp_aac} -i {temp_mp4} -c:v copy -c:a copy {output_file}"
        os.system(cmd_combine_audio)
        
        # Remove temporary files
        try:
            os.remove(temp_aac)
            os.remove(temp_mp4)
        except Exception as e:
            logger.error(f"Error removing temp files: {e}")

    # def mirror_index(self, size, index):
    #     turn = index // size
    #     res = index % size
    #     if turn % 2 == 0:
    #         return res
    #     else:
    #         return size - res - 1 
    
    def get_custom_audio_stream(self, audiotype):
        idx = self.custom_audio_index[audiotype]
        audio_arr = self.custom_audio_cycle[audiotype]
        stream = audio_arr[idx:idx+self.chunk]
        if stream.shape[0] < self.chunk:
            padded = np.zeros(self.chunk, dtype=np.float32)
            padded[:stream.shape[0]] = stream
            stream = padded
        self.custom_audio_index[audiotype] += self.chunk
        if self.custom_audio_index[audiotype] >= audio_arr.shape[0]:
            self.custom_audio_index[audiotype] = 0
            if self.custom_img_cycle.get(audiotype) is None:
                self.custom_audiotype = 1
        return stream
    
    def set_custom_state(self, audiotype, reinit=True, speak_voice_text=True):
        print('set_custom_state:', audiotype)
        if self.custom_img_cycle.get(audiotype) is None and self.custom_audio_index.get(audiotype) is None:
            return
        self.custom_audiotype = audiotype
        self._action_has_spoken = False
        if reinit:
            if audiotype in self.custom_audio_index:
                self.custom_audio_index[audiotype] = 0
            if audiotype in self.custom_index:
                self.custom_index[audiotype] = 0
        if speak_voice_text:
            voice_text = getattr(self, 'custom_voice_text', {}).get(audiotype, '')
            if voice_text:
                self.put_msg_txt(voice_text)

    def supports_action_lipsync(self, audiotype: int) -> bool:
        """Override in subclasses that can run lip-sync directly on custom action frames."""
        return False

    def inference_batch_items(self, frame_refs: list[tuple[int, int]], audiofeat_batch):
        """Default fallback for subclasses that only implement index-based inference_batch."""
        start_idx = frame_refs[0][1] if frame_refs else 0
        return self.inference_batch(start_idx, audiofeat_batch)

    def paste_back_frame_ref(self, pred_frame, frame_ref: tuple[int, int]):
        """Default fallback pasting back to base avatar frames."""
        _, idx = frame_ref
        return self.paste_back_frame(pred_frame, idx)

    def _has_pending_speech(self) -> bool:
        """Return True if TTS or ASR still has queued audio/text waiting to be spoken."""
        if hasattr(self, 'asr') and hasattr(self.asr, 'queue') and not self.asr.queue.empty():
            return True
        if hasattr(self, 'tts') and hasattr(self.tts, 'msgqueue') and not self.tts.msgqueue.empty():
            return True
        return False

    def _next_action_frame_idx(self, audiotype: int, ping_pong: bool = False) -> int:
        """Advance custom action frame index.
        - ping_pong=True (while speaking): smoothly loops 0 -> N-1 -> 0 -> ... via mirror_index.
        - ping_pong=False (silent standalone action): plays once 0 -> N-1, then resets to 0.
        """
        frames = self.custom_img_cycle[audiotype]
        n = len(frames)
        if n <= 0:
            return 0
        cur = self.custom_index.get(audiotype, 0)
        if ping_pong:
            fidx = mirror_index(n, cur)
            self.custom_index[audiotype] = cur + 1
            return fidx
        if cur >= n:
            cur = n - 1
        self.custom_index[audiotype] = cur + 1
        if self.custom_index[audiotype] >= n:
            self.custom_index[audiotype] = 0
            if audiotype in self.custom_audio_index:
                self.custom_audio_index[audiotype] = 0
            if self.custom_audiotype == audiotype:
                self.custom_audiotype = 0
        return cur

    # ========================== Core Rendering & Pipeline Bridge ==========================
    def get_avatar_length(self):
        if hasattr(self, 'frame_list_cycle'):
            return len(self.frame_list_cycle)
        return 1
        
    def inference(self, quit_event):
        length = self.get_avatar_length()
        index = 0
        count = 0
        counttime = 0
        last_speaking = False

        # syncnet_T = 12  # Time steps
        # weight_dtype = torch.float16  # Data type
        # infernum = 0
        logger.info('start inference')
        while not quit_event.is_set():
            starttime = time.perf_counter()
            audiofeat_batch = []
            try:
                audiofeat_batch = self.asr.feat_queue.get(block=True, timeout=1)
            except queue.Empty:
                continue
                
            is_all_silence = True
            audio_frames: list[AudioFrameData] = []
            for _ in range(self.batch_size * 2):
                audioframe:AudioFrameData = self.asr.output_queue.get()
                if audioframe.type == 0:
                    is_all_silence = False               
                audio_frames.append(audioframe)

             # Detect state transition
            current_speaking = not is_all_silence

            if is_all_silence: # All silence data: only need fullimg, no inference required
                # If an action was playing alongside speech and speech has now finished
                # (no more queued TTS/ASR audio), smoothly return to idle.
                if self.custom_audiotype > 1 and self._action_has_spoken and not self._has_pending_speech():
                    self.custom_audiotype = 0
                    self._action_has_spoken = False

                for i in range(self.batch_size):
                    atype = self.custom_audiotype
                    if atype > 1 and self.custom_img_cycle.get(atype) is not None:
                        # If between consecutive sentences of the same reply, keep ping-ponging smoothly
                        fidx = self._next_action_frame_idx(atype, ping_pong=self._action_has_spoken)
                        frame_ref = (atype, fidx)
                    elif self.custom_index.get(1) is not None and self.custom_img_cycle.get(1) is not None:
                        fidx = mirror_index(len(self.custom_img_cycle[1]), self.custom_index[1])
                        self.custom_index[1] += 1
                        frame_ref = (1, fidx)
                    else:
                        fidx = mirror_index(length, index)
                        index = index + 1
                        frame_ref = (0, fidx)
                    self.res_frame_queue.put((None, audio_frames[i*2:i*2+2], frame_ref))
            else:
                if current_speaking and not last_speaking and self.custom_index.get(1) is not None: # Transition from silence to speaking with custom static video
                    index = 0
                if self.custom_audiotype > 1:
                    self._action_has_spoken = True
                t = time.perf_counter()

                frame_refs: list[tuple[int, int]] = []
                for i in range(self.batch_size):
                    atype = self.custom_audiotype
                    if atype > 1 and self.supports_action_lipsync(atype):
                        fidx = self._next_action_frame_idx(atype, ping_pong=True)
                        frame_refs.append((atype, fidx))
                    else:
                        fidx = mirror_index(length, index)
                        index = index + 1
                        frame_refs.append((0, fidx))

                pred = self.inference_batch_items(frame_refs, audiofeat_batch)

                counttime += (time.perf_counter() - t)
                count += self.batch_size
                if count >= 100:
                    logger.info(f"------actual avg infer fps:{count/counttime:.4f}")
                    count = 0
                    counttime = 0
                for i, res_frame in enumerate(pred):
                    self.res_frame_queue.put((res_frame, audio_frames[i*2:i*2+2], frame_refs[i]))
                    
            if current_speaking != last_speaking:
                logger.info(f"inference state switch: {'speaking' if last_speaking else 'silent'} -> {'speaking' if current_speaking else 'silent'}")
                last_speaking = current_speaking         
        logger.info('baseavatar inference thread stop')

    def process_frames(self,quit_event):
        enable_transition = True   # Smooth crossfade between idle / speaking / custom actions
        _transition_duration = 0.2 # ~5 frames @ 25fps
        _last_speaking = False
        _last_source_key = None    # (is_speaking, active_audiotype)
        _transition_start = 0.0
        _transition_from_frame = None
        _last_output_frame = None

        self.output.start()
        
        while not quit_event.is_set():
            try:
                audio_frames: list[AudioFrameData]
                res_frame, audio_frames, frame_ref = self.res_frame_queue.get(block=True, timeout=1)
            except queue.Empty:
                continue

            if isinstance(frame_ref, tuple):
                active_atype, idx = frame_ref
            else:
                active_atype, idx = 0, frame_ref
            
            # Detect state / action transition
            current_speaking = not (audio_frames[0].type!=0 and audio_frames[1].type!=0)
            if current_speaking != _last_speaking:
                logger.info(f"state switch: {'speaking' if _last_speaking else 'silent'} -> {'speaking' if current_speaking else 'silent'}")
            _last_speaking = current_speaking

            source_key = (current_speaking, active_atype)
            if enable_transition and _last_source_key is not None and source_key != _last_source_key:
                _transition_start = time.time()
                if _last_output_frame is not None:
                    _transition_from_frame = _last_output_frame.copy()
            _last_source_key = source_key

            if audio_frames[0].type!=0 and audio_frames[1].type!=0: # All silence / silent action
                self.speaking = False
                if active_atype > 0 and self.custom_img_cycle.get(active_atype) is not None:
                    target_frame = self.custom_img_cycle[active_atype][idx]
                else:
                    target_frame = self.frame_list_cycle[idx]
            else:
                self.speaking = True
                try:
                    target_frame = self.paste_back_frame_ref(res_frame, (active_atype, idx))
                except Exception as e:
                    logger.warning(f"paste_back_frame error: {e}")
                    continue

            if (
                enable_transition
                and _transition_from_frame is not None
                and _transition_from_frame.shape == target_frame.shape
            ):
                elapsed = time.time() - _transition_start
                if elapsed < _transition_duration:
                    alpha = min(1.0, max(0.0, elapsed / _transition_duration))
                    combine_frame = cv2.addWeighted(_transition_from_frame, 1.0 - alpha, target_frame, alpha, 0)
                else:
                    combine_frame = target_frame
                    _transition_from_frame = None
            else:
                combine_frame = target_frame

            if enable_transition:
                _last_output_frame = combine_frame

            cv2.putText(combine_frame, "LiveTalking", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (128,128,128), 1)
            
            # Push video frame via unified output interface
            self.output.push_video_frame(combine_frame)
            self.record_video_data(combine_frame)

            for audio_frame in audio_frames:
                #frame,type,eventpoint = audio_frame
                frame = (audio_frame.data * 32767).astype(np.int16)

                # Push audio frame via unified output interface
                self.output.push_audio_frame(frame, audio_frame.userdata)
                self.record_audio_data(frame)
                
            # if self.opt.transport == 'virtualcam' and hasattr(self.output, '_cam') and self.output._cam:
            #     self.output._cam.sleep_until_next_frame()

        self.output.stop()
        logger.info('baseavatar process_frames thread stop') 

    def render(self,quit_event):
        self.quit_event = quit_event
        
        self.init_customindex()
        self.tts.render(quit_event)

        infer_quit_event = mp.Event()
        infer_thread = Thread(target=self.inference, args=(infer_quit_event,))
        infer_thread.start()
        
        process_quit_event = Event()
        process_thread = Thread(target=self.process_frames, args=(process_quit_event,))
        process_thread.start()

        count=0
        totaltime=0
        _starttime=time.perf_counter()
        _totalframe=0
        while not quit_event.is_set(): 
            t = time.perf_counter()
            self.asr.run_step()

            buffer_size = self.output.get_buffer_size() if hasattr(self.output, 'get_buffer_size') else 0
            if buffer_size >= 5:
                logger.debug('sleep qsize=%d', buffer_size)
                time.sleep(0.04 * buffer_size * 0.8)
        logger.info('baseavatar render thread stop')

        infer_quit_event.set()
        infer_thread.join()

        process_quit_event.set()
        process_thread.join()

