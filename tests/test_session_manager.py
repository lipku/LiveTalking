import asyncio
import importlib.util
from pathlib import Path
import sys
import threading
import types
import unittest
from unittest.mock import Mock, patch


def load_session_manager():
    """Exercise session accounting without loading GPU/model dependencies."""
    logger_module = types.ModuleType("utils.logger")
    logger_module.logger = Mock()
    avatar_module = types.ModuleType("avatars.base_avatar")
    avatar_module.BaseAvatar = object
    path = Path(__file__).resolve().parents[1] / "server/session_manager.py"
    spec = importlib.util.spec_from_file_location("session_manager_under_test", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {
        "utils.logger": logger_module,
        "avatars.base_avatar": avatar_module,
    }):
        spec.loader.exec_module(module)
    return module


class SessionCapacityTests(unittest.IsolatedAsyncioTestCase):
    async def test_burst_of_requests_cannot_exceed_capacity(self):
        module = load_session_manager()
        manager = module.SessionManager()
        manager.set_max_session(3)
        release = threading.Event()
        build_calls = []
        calls_lock = threading.Lock()

        def build(sessionid, params):
            with calls_lock:
                build_calls.append(sessionid)
            if not release.wait(timeout=5):
                raise TimeoutError("test did not release builders")
            return object()

        manager.init_builder(build)
        tasks = [asyncio.create_task(manager.create_session({}, str(i)))
                 for i in range(100)]
        try:
            # Let every coroutine attempt admission while builders are blocked.
            await asyncio.sleep(0)
            self.assertEqual(len(manager.sessions), 3)
            self.assertEqual(sum(task.done() for task in tasks), 97)
        finally:
            release.set()
            results = await asyncio.gather(*tasks, return_exceptions=True)
        self.assertEqual(sum(isinstance(r, module.MaxSessionError) for r in results), 97)
        self.assertEqual(sum(isinstance(r, str) for r in results), 3)
        self.assertEqual(len(build_calls), 3)

    async def test_loading_session_reserves_capacity(self):
        module = load_session_manager()
        manager = module.SessionManager()
        manager.set_max_session(1)
        started = asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()
        avatar = object()

        def build(sessionid, params):
            if sessionid == "first":
                loop.call_soon_threadsafe(started.set)
                if not release.wait(timeout=5):
                    raise TimeoutError("test did not release builder")
            return avatar

        manager.init_builder(build)
        first = asyncio.create_task(manager.create_session({}, "first"))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            with self.assertRaises(module.MaxSessionError):
                await manager.create_session({}, "second")
            self.assertEqual(list(manager.sessions), ["first"])
            self.assertFalse(manager.has_session("first"))
        finally:
            release.set()
            await first
        self.assertIs(manager.get_session("first"), avatar)
        manager.remove_session("first")
        await manager.create_session({}, "second")

    async def test_failed_builder_releases_reservation(self):
        module = load_session_manager()
        manager = module.SessionManager()

        def fail(sessionid, params):
            raise RuntimeError("model load failed")

        manager.init_builder(fail)
        with self.assertRaisesRegex(RuntimeError, "model load failed"):
            await manager.create_session({}, "failed")
        self.assertEqual(manager.sessions, {})
        avatar = object()
        manager.init_builder(lambda sessionid, params: avatar)
        await manager.create_session({}, "retry")
        self.assertIs(manager.get_session("retry"), avatar)

    async def test_duplicate_id_does_not_replace_an_existing_session(self):
        module = load_session_manager()
        manager = module.SessionManager()
        manager.set_max_session(2)
        builder = Mock(return_value=object())
        manager.init_builder(builder)
        await manager.create_session({}, "same")
        avatar = manager.get_session("same")
        with self.assertRaisesRegex(ValueError, "Session already exists"):
            await manager.create_session({}, "same")
        self.assertIs(manager.get_session("same"), avatar)
        self.assertEqual(builder.call_count, 1)

    async def test_executor_submission_failure_releases_reservation(self):
        module = load_session_manager()
        manager = module.SessionManager()
        manager.init_builder(Mock())
        loop = asyncio.get_running_loop()
        with patch.object(loop, "run_in_executor", side_effect=RuntimeError("executor stopped")):
            with self.assertRaisesRegex(RuntimeError, "executor stopped"):
                await manager.create_session({}, "failed")
        self.assertEqual(manager.sessions, {})

    async def test_cleanup_still_signals_quit_when_flush_fails(self):
        module = load_session_manager()
        manager = module.SessionManager()
        avatar = types.SimpleNamespace(
            quit_event=threading.Event(),
            flush_talk=Mock(side_effect=RuntimeError("flush failed")),
        )
        manager.add_session("ready", avatar)
        manager.remove_session("ready")
        self.assertEqual(manager.sessions, {})
        self.assertTrue(avatar.quit_event.is_set())

    async def test_same_id_cannot_replace_a_pending_build(self):
        module = load_session_manager()
        manager = module.SessionManager()
        manager.set_max_session(2)
        started = asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()
        calls = []

        def build(sessionid, params):
            calls.append(sessionid)
            loop.call_soon_threadsafe(started.set)
            if not release.wait(timeout=5):
                raise TimeoutError("test did not release builder")
            return object()

        manager.init_builder(build)
        task = asyncio.create_task(manager.create_session({}, "same"))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            with self.assertRaisesRegex(ValueError, "Session already exists"):
                await manager.create_session({}, "same")
        finally:
            release.set()
            await task
        self.assertEqual(calls, ["same"])

    async def check_cancelled_build(self, fails=False):
        module = load_session_manager()
        manager = module.SessionManager()
        started = asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()
        avatar = types.SimpleNamespace(quit_event=threading.Event(), flush_talk=Mock())

        def build(sessionid, params):
            loop.call_soon_threadsafe(started.set)
            if not release.wait(timeout=5):
                raise TimeoutError("test did not release builder")
            if fails:
                raise RuntimeError("model load failed after cancellation")
            return avatar

        manager.init_builder(build)
        task = asyncio.create_task(manager.create_session({}, "cancelled"))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            # The executor is still loading: accepting another build now would
            # exceed the real capacity even though the HTTP caller has gone.
            with self.assertRaises(module.MaxSessionError):
                await manager.create_session({}, "too-early")
        finally:
            release.set()
            if not task.done():
                await task

        async def wait_for_cleanup():
            while "cancelled" in manager.sessions:
                await asyncio.sleep(0)

        await asyncio.wait_for(wait_for_cleanup(), timeout=2)
        self.assertEqual(manager.sessions, {})
        if not fails:
            avatar.flush_talk.assert_called_once_with()
            self.assertTrue(avatar.quit_event.is_set())
        manager.init_builder(lambda sessionid, params: object())
        await manager.create_session({}, "replacement")

    async def test_cancelled_build_keeps_capacity_until_result_is_cleaned_up(self):
        await self.check_cancelled_build()

    async def test_cancelled_failed_build_releases_capacity(self):
        await self.check_cancelled_build(fails=True)

    async def test_removing_a_loading_session_does_not_release_running_build(self):
        module = load_session_manager()
        manager = module.SessionManager()
        started = asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()
        avatar = types.SimpleNamespace(quit_event=threading.Event(), flush_talk=Mock())

        def build(sessionid, params):
            loop.call_soon_threadsafe(started.set)
            if not release.wait(timeout=5):
                raise TimeoutError("test did not release builder")
            return avatar

        manager.init_builder(build)
        task = asyncio.create_task(manager.create_session({}, "removed"))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            manager.remove_session("removed")
            with self.assertRaises(module.MaxSessionError):
                await manager.create_session({}, "replacement")
            with self.assertRaises(ValueError):
                manager.add_session("removed", object())
        finally:
            release.set()
            result = await asyncio.gather(task, return_exceptions=True)
        self.assertIsInstance(result[0], asyncio.CancelledError)
        self.assertEqual(manager.sessions, {})
        self.assertTrue(avatar.quit_event.is_set())

    async def test_duplicate_pending_id_is_rejected_after_removal(self):
        module = load_session_manager()
        manager = module.SessionManager()
        manager.set_max_session(2)
        started = asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()

        def build(sessionid, params):
            loop.call_soon_threadsafe(started.set)
            if not release.wait(timeout=5):
                raise TimeoutError("test did not release builder")
            return object()

        manager.init_builder(build)
        task = asyncio.create_task(manager.create_session({}, "removed"))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            manager.remove_session("removed")
            with self.assertRaises(ValueError):
                await manager.create_session({}, "removed")
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)


if __name__ == "__main__":
    unittest.main()
