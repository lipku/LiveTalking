import importlib.util
import logging
import queue
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


MODULE_PATH = Path(__file__).resolve().parents[1] / "streamout" / "virtualcam.py"


def _module(name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    return module


class FakeCamera:
    device = "fake"

    def __init__(self, **kwargs):
        self.frames = queue.Queue()

    def send(self, frame):
        self.frames.put(frame)

    def close(self):
        pass


class VirtualCamOutputTest(unittest.TestCase):
    def test_video_loop_sends_rgb_frames(self):
        class BaseOutput:
            def __init__(self, opt=None, parent=None):
                pass

        stubs = {
            "streamout": _module("streamout"),
            "streamout.base_output": _module("streamout.base_output", BaseOutput=BaseOutput),
            "registry": _module("registry", register=lambda *args: lambda cls: cls),
            "utils": _module("utils"),
            "utils.logger": _module("utils.logger", logger=logging.getLogger("test")),
            "pyvirtualcam": _module("pyvirtualcam", Camera=FakeCamera),
        }
        with patch.dict(sys.modules, stubs):
            spec = importlib.util.spec_from_file_location("virtualcam_under_test", MODULE_PATH)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            output = module.VirtualCamOutput(types.SimpleNamespace(W=2, H=2, fps=25))
            output._cam = FakeCamera()
            output._quit_event = threading.Event()
            output._video_queue = queue.Queue()
            output._video_queue.put(np.full((2, 2, 3), (255, 0, 0), dtype=np.uint8))  # blue in BGR

            thread = threading.Thread(target=output._video_loop, daemon=True)
            thread.start()
            try:
                frame = output._cam.frames.get(timeout=5)
            except queue.Empty:
                self.fail("the video thread sent no frame")
            finally:
                output._quit_event.set()
                thread.join(timeout=5)

        self.assertEqual(frame[0, 0].tolist(), [0, 0, 255])


if __name__ == "__main__":
    unittest.main()
