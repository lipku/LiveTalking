###############################################################################
#  全局会话管理器 (Session Manager)
###############################################################################

import asyncio
import uuid
from typing import Dict, Optional
from utils.logger import logger
from avatars.base_avatar import BaseAvatar


class MaxSessionError(Exception):
    """会话数达到上限时抛出"""
    pass


class SessionExistsError(ValueError):
    """The requested ID is already active or still being initialized."""
    pass

def _rand_session_id() -> str:
    """生成 UUID session ID"""
    return str(uuid.uuid4())

class SessionManager:
    """
    全局数字人会话管理器。
    
    统一管理 avatar_sessions 生命周期，并在脱离 WebRTC 时依然保持服务可用。
    """
    _instance = None
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if not hasattr(self, "initialized"):
            self.sessions: Dict[str, BaseAvatar] = {}
            self._pending_sessions = set()
            self.build_session_fn = None
            self.max_session = 1   # default, override via set_max_session()
            self.initialized = True

    def set_max_session(self, n: int):
        """设置最大并发会话数"""
        self.max_session = max(1, n)

    def init_builder(self, build_session_fn):
        """配置用于构建 avatar_session 的工厂函数"""
        self.build_session_fn = build_session_fn
        
    def get_session(self, sessionid: str) -> Optional[BaseAvatar]:
        """获取已存活的会话"""
        return self.sessions.get(sessionid)

    def has_session(self, sessionid: str) -> bool:
        """检查会话是否存在"""
        return sessionid in self.sessions and self.sessions[sessionid] is not None
        
    async def create_session(self, params: dict, sessionid: str = None) -> str:
        """
        在异步环境中创建一个新会话
        如果 sessionid 为 None，则自动生成。
        """
        if self.build_session_fn is None:
            raise Exception("SessionManager builder not initialized")
            
        if sessionid is None:
            sessionid = _rand_session_id()

        if sessionid in self.sessions or sessionid in self._pending_sessions:
            raise SessionExistsError(f"Session already exists: {sessionid}")
            
        # 检查是否达到最大会话数
        # Model builds run in the executor. Their placeholders must also reserve
        # capacity before yielding, otherwise concurrent requests exceed the limit.
        active_count = len(self.sessions.keys() | self._pending_sessions)
        if active_count >= self.max_session:
            raise MaxSessionError(
                f"Maximum session limit reached ({active_count}/{self.max_session})"
            )

        logger.info('Creating sessionid=%s, current session num=%d', sessionid, active_count)
        # 预先占位防止重复
        self.sessions[sessionid] = None
        self._pending_sessions.add(sessionid)

        # 在线程池中构建 session（加载模型非常耗时）
        try:
            build_future = asyncio.get_running_loop().run_in_executor(
                None, self.build_session_fn, sessionid, params
            )
            # asyncio.wait does not cancel the executor future with the caller.
            await asyncio.wait({build_future})
            avatar_session = build_future.result()
        except asyncio.CancelledError:
            # Cancelling the request cannot stop an already-running model build.
            # Keep its slot reserved until completion, then dispose the result.
            def cleanup_cancelled_build(future):
                try:
                    if future.cancelled():
                        return
                    avatar_session = future.result()
                except Exception:
                    logger.exception("Cancelled session %s build failed", sessionid)
                else:
                    self._cleanup_session(sessionid, avatar_session)
                finally:
                    self.sessions.pop(sessionid, None)
                    self._pending_sessions.discard(sessionid)

            build_future.add_done_callback(cleanup_cancelled_build)
            raise
        except Exception:
            self.sessions.pop(sessionid, None)
            self._pending_sessions.discard(sessionid)
            raise
        self._pending_sessions.discard(sessionid)
        if sessionid not in self.sessions:
            # Removal during initialization must not resurrect the session.
            self._cleanup_session(sessionid, avatar_session)
            raise asyncio.CancelledError("Session removed during initialization")
        self.sessions[sessionid] = avatar_session
        return sessionid
        
    def add_session(self, sessionid: str, avatar_session: BaseAvatar):
        """同步添加静态或外部管理的会话（供非服务端入口调用）"""
        if sessionid in self._pending_sessions:
            raise SessionExistsError(f"Session still initializing: {sessionid}")
        self.sessions[sessionid] = avatar_session
        
    def remove_session(self, sessionid: str):
        """销毁会话资源：置位 quit_event，级联停掉 render/推理/合帧/TTS 线程"""
        if sessionid in self.sessions:
            logger.info(f"Removing session {sessionid}")
            avatar_session = self.sessions.pop(sessionid, None)
            self._cleanup_session(sessionid, avatar_session)

    def _cleanup_session(self, sessionid, avatar_session):
        try:
            if avatar_session is not None and getattr(avatar_session, 'quit_event', None) is not None:
                try:
                    avatar_session.flush_talk()
                finally:
                    avatar_session.quit_event.set()
        except Exception:
            logger.exception(f"session {sessionid} cleanup error")

# 单例抛出
session_manager = SessionManager()
