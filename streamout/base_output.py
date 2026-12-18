###############################################################################
#  Output Mode Base Class — Video/Audio Output Interface
###############################################################################

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional
from numpy.typing import NDArray
import numpy as np

if TYPE_CHECKING:
    from avatars.base_avatar import BaseAvatar


class BaseOutput(ABC):
    """
    Abstract base class for output transport modes.
    
    Implementations must provide:
    1. start(): Start output
    2. push_video_frame(): Push a video frame
    3. push_audio_frame(): Push an audio frame
    4. stop(): Stop output
    """

    def __init__(self, opt=None, parent: Optional['BaseAvatar'] = None, **kwargs):
        self.opt = opt
        self.parent = parent

    @abstractmethod
    def start(self) -> None:
        """Start output channel"""
        ...

    @abstractmethod
    def push_video_frame(self, frame) -> None:
        """Push a video frame"""
        ...

    @abstractmethod
    def push_audio_frame(self, frame:NDArray[np.int16], eventpoint=None) -> None:
        """Push an audio frame"""
        ...


    def get_buffer_size(self) -> int:
        """Get the number of queued frames in the underlying send queue for engine throttling"""
        return 0

    @abstractmethod
    def stop(self) -> None:
        """Stop output channel"""
        ...
