###############################################################################
#  Global Session Manager
###############################################################################

import asyncio
import uuid
from typing import Dict, Optional
from utils.logger import logger
from avatars.base_avatar import BaseAvatar


class MaxSessionError(Exception):
    """Raised when the maximum number of concurrent sessions is reached"""
    pass

def _rand_session_id() -> str:
    """Generate a UUID session ID"""
    return str(uuid.uuid4())

class SessionManager:
    """
    Global digital human session manager.
    
    Manages avatar_sessions lifecycle uniformly and keeps the service usable even without WebRTC.
    """
    _instance = None
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if not hasattr(self, "initialized"):
            self.sessions: Dict[str, BaseAvatar] = {}
            self.build_session_fn = None
            self.max_session = 1   # default, override via set_max_session()
            self.initialized = True

    def set_max_session(self, n: int):
        """Set maximum number of concurrent sessions"""
        self.max_session = max(1, n)

    def init_builder(self, build_session_fn):
        """Configure the factory function used to build avatar_session"""
        self.build_session_fn = build_session_fn
        
    def get_session(self, sessionid: str) -> Optional[BaseAvatar]:
        """Get an active session"""
        return self.sessions.get(sessionid)

    def has_session(self, sessionid: str) -> bool:
        """Check whether a session exists"""
        return sessionid in self.sessions and self.sessions[sessionid] is not None
        
    async def create_session(self, params: dict, sessionid: str = None) -> str:
        """
        Create a new session in an async context.
        If sessionid is None, one is generated automatically.
        """
        if self.build_session_fn is None:
            raise Exception("SessionManager builder not initialized")
            
        if sessionid is None:
            sessionid = _rand_session_id()
            
        # Check whether maximum session count is reached
        active_count = sum(1 for s in self.sessions.values() if s is not None)
        if active_count >= self.max_session:
            raise MaxSessionError(
                f"Maximum session limit reached ({active_count}/{self.max_session})"
            )

        logger.info('Creating sessionid=%s, current session num=%d', sessionid, active_count)
        # Reserve slot beforehand to prevent duplicates
        self.sessions[sessionid] = None

        # Build session in thread pool (loading models is time-consuming)
        avatar_session = await asyncio.get_event_loop().run_in_executor(
            None, self.build_session_fn, sessionid, params
        )
        self.sessions[sessionid] = avatar_session
        return sessionid
        
    def add_session(self, sessionid: str, avatar_session: BaseAvatar):
        """Synchronously add a static or externally managed session (for non-server entry points)"""
        self.sessions[sessionid] = avatar_session
        
    def remove_session(self, sessionid: str):
        """Destroy session resources: set quit_event to cascade-stop render/inference/frame/TTS threads"""
        if sessionid in self.sessions:
            logger.info(f"Removing session {sessionid}")
            avatar_session = self.sessions.pop(sessionid, None)
            try:
                if avatar_session is not None and getattr(avatar_session, 'quit_event', None) is not None:
                    avatar_session.flush_talk()
                    avatar_session.quit_event.set()
            except Exception:
                logger.exception(f"session {sessionid} cleanup error")

# Export singleton instance
session_manager = SessionManager()
