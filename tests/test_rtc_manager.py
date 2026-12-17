"""In-process request-handler tests; no real ICE, sockets or avatar inference."""
import asyncio
import importlib.util
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch

from aiohttp.test_utils import make_mocked_request
from test_session_manager import load_session_manager


def load_rtc_manager():
    sessions = load_session_manager()
    logger_module = types.ModuleType("utils.logger")
    logger_module.logger = Mock()

    class PeerConnection:
        instances = []
        remote_started = None
        release_remote = None

        def __init__(self, **kwargs):
            self.events = {}
            self.connectionState = "new"
            self.closed = False
            self.instances.append(self)

        def on(self, name):
            def register(fn):
                self.events[name] = fn
                return fn
            return register

        def addTrack(self, track):
            pass

        def getTransceivers(self):
            return [Mock(), Mock()]

        async def setRemoteDescription(self, offer):
            if offer.sdp == "bad":
                raise ValueError("invalid SDP")
            if offer.sdp == "wait":
                self.remote_started.set()
                await self.release_remote.wait()

        async def createAnswer(self):
            return types.SimpleNamespace(sdp="answer", type="answer")

        async def setLocalDescription(self, answer):
            self.localDescription = answer

        async def close(self):
            self.closed = True
            self.connectionState = "closed"

    aiortc = types.ModuleType("aiortc")
    aiortc.RTCPeerConnection = PeerConnection
    aiortc.RTCSessionDescription = types.SimpleNamespace
    aiortc.RTCIceServer = types.SimpleNamespace
    aiortc.RTCConfiguration = types.SimpleNamespace
    sender = types.ModuleType("aiortc.rtcrtpsender")
    sender.RTCRtpSender = types.SimpleNamespace(getCapabilities=lambda kind: types.SimpleNamespace(codecs=[]))
    player = types.ModuleType("server.webrtc")
    player.HumanPlayer = lambda avatar: types.SimpleNamespace(audio=object(), video=object())
    injected = {
        "aiortc": aiortc,
        "aiortc.rtcrtpsender": sender,
        "utils.logger": logger_module,
        "server.session_manager": sessions,
        "server.webrtc": player,
    }
    path = Path(__file__).resolve().parents[1] / "server/rtc_manager.py"
    spec = importlib.util.spec_from_file_location("rtc_manager_under_test", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, injected):
        spec.loader.exec_module(module)
    return module, sessions.session_manager, PeerConnection, injected


def request_for(kind, sdp="good", sessionid="test"):
    if kind == "offer":
        request = make_mocked_request("POST", "/offer", headers={"Content-Type": "application/json"})
        request._read_bytes = json.dumps({"sdp": sdp, "type": "offer"}).encode()
    else:
        request = make_mocked_request("POST", "/whep?sessionid=" + sessionid,
                                      headers={"Content-Type": "application/sdp"})
        request._read_bytes = sdp.encode()
    return request


class RTCSessionLifecycleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.module, self.sessions, self.pc_class, injected = load_rtc_manager()
        self.modules_patch = patch.dict(sys.modules, injected)
        self.modules_patch.start()
        self.addCleanup(self.modules_patch.stop)
        self.manager = self.module.RTCManager(types.SimpleNamespace(stun=""))
        self.avatars = []

        def build(sessionid, params):
            avatar = types.SimpleNamespace(quit_event=__import__("threading").Event(), flush_talk=Mock())
            self.avatars.append(avatar)
            return avatar

        self.sessions.init_builder(build)
        self.build = build

    async def call(self, kind, sdp="good", sessionid="test"):
        handler = self.manager.handle_offer if kind == "offer" else self.manager.handle_whep
        return await handler(request_for(kind, sdp, sessionid))

    async def test_success_and_close_release_session_and_capacity(self):
        for kind in ("offer", "whep"):
            with self.subTest(kind=kind):
                response = await self.call(kind)
                self.assertEqual(response.status, 200 if kind == "offer" else 201)
                if kind == "offer":
                    body = json.loads(response.text)
                    self.assertEqual(body["sdp"], "answer")
                    sid = body["sessionid"]
                else:
                    sid = response.headers["X-Session-ID"]
                self.assertTrue(self.sessions.has_session(sid))
                pc = self.pc_class.instances[-1]
                pc.connectionState = "closed"
                await pc.events["connectionstatechange"]()
                self.assertEqual(self.sessions.sessions, {})
                self.assertEqual(self.manager.pcs, set())
                self.assertTrue(self.avatars[-1].quit_event.is_set())

    async def test_capacity_rejection_preserves_existing_session(self):
        avatar = object()
        self.sessions.add_session("existing", avatar)
        offer = await self.call("offer")
        self.assertEqual(json.loads(offer.text)["code"], -1)
        whep = await self.call("whep")
        self.assertEqual(whep.status, 503)
        self.assertIs(self.sessions.get_session("existing"), avatar)
        self.assertEqual(self.pc_class.instances, [])

    async def test_duplicate_whep_id_returns_conflict_without_overwrite(self):
        self.sessions.set_max_session(2)
        avatar = object()
        self.sessions.add_session("same", avatar)
        response = await self.call("whep", sessionid="same")
        self.assertEqual(response.status, 409)
        self.assertIs(self.sessions.get_session("same"), avatar)
        self.assertEqual(self.pc_class.instances, [])

    async def test_failed_sdp_releases_session_and_peer_connection(self):
        for kind in ("offer", "whep"):
            with self.subTest(kind=kind):
                with self.assertRaisesRegex(ValueError, "invalid SDP"):
                    await self.call(kind, sdp="bad")
                self.assertEqual(self.sessions.sessions, {})
                self.assertEqual(self.manager.pcs, set())
                self.assertTrue(self.pc_class.instances[-1].closed)
                self.assertTrue(self.avatars[-1].quit_event.is_set())

    async def test_cancelled_negotiation_releases_session_and_peer_connection(self):
        for kind in ("offer", "whep"):
            with self.subTest(kind=kind):
                self.pc_class.remote_started = asyncio.Event()
                self.pc_class.release_remote = asyncio.Event()
                task = asyncio.create_task(self.call(kind, sdp="wait"))
                try:
                    await asyncio.wait_for(self.pc_class.remote_started.wait(), timeout=2)
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                finally:
                    self.pc_class.release_remote.set()
                    await asyncio.gather(task, return_exceptions=True)
                self.assertEqual(self.sessions.sessions, {})
                self.assertEqual(self.manager.pcs, set())
                self.assertTrue(self.pc_class.instances[-1].closed)
                self.assertTrue(self.avatars[-1].quit_event.is_set())

    async def test_peer_constructor_failure_releases_session(self):
        with patch.object(self.module, "RTCPeerConnection", side_effect=RuntimeError("cannot create peer")):
            with self.assertRaisesRegex(RuntimeError, "cannot create peer"):
                await self.call("offer")
        self.assertEqual(self.sessions.sessions, {})
        self.assertEqual(self.manager.pcs, set())
        self.assertTrue(self.avatars[-1].quit_event.is_set())

    async def test_capacity_and_cancellation_during_handler_model_load(self):
        import threading
        started = asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()

        def slow_build(sid, params):
            loop.call_soon_threadsafe(started.set)
            if not release.wait(timeout=5):
                raise TimeoutError("test did not release builder")
            return self.build(sid, params)

        self.sessions.init_builder(slow_build)
        task = asyncio.create_task(self.call("offer"))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            response = await self.call("whep")
            self.assertEqual(response.status, 503)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(len(self.sessions._pending_sessions), 1)
            self.assertEqual(self.pc_class.instances, [])
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)

        async def wait_cleanup():
            while self.sessions._pending_sessions:
                await asyncio.sleep(0)

        await asyncio.wait_for(wait_cleanup(), timeout=2)
        self.assertEqual(self.sessions.sessions, {})
        self.assertTrue(self.avatars[-1].quit_event.is_set())

    async def test_ready_sessions_remain_usable_by_business_routes(self):
        avatar_routes = types.ModuleType("server.avatar_routes")
        avatar_routes.setup_avatar_routes = Mock()
        path = Path(__file__).resolve().parents[1] / "server/routes.py"
        spec = importlib.util.spec_from_file_location("business_routes_under_test", path)
        routes = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"server.avatar_routes": avatar_routes}):
            spec.loader.exec_module(routes)

        avatar = types.SimpleNamespace(
            put_msg_txt=Mock(), flush_talk=Mock(), is_speaking=lambda: True,
            recording=False, opt=types.SimpleNamespace(model="test", avatar_id="test"),
        )
        self.sessions.add_session("ready", avatar)
        request = make_mocked_request("POST", "/human", headers={"Content-Type": "application/json"})
        request._read_bytes = json.dumps({"sessionid": "ready", "type": "echo", "text": "hello"}).encode()
        response = await routes.human(request)
        self.assertEqual(json.loads(response.text)["code"], 0)
        avatar.put_msg_txt.assert_called_once_with("hello", {})

        response = await routes.admin_sessions(make_mocked_request("GET", "/api/admin/sessions"))
        self.assertEqual(json.loads(response.text)["data"]["sessions"][0]["sessionid"], "ready")
        request = make_mocked_request("POST", "/interrupt_talk", headers={"Content-Type": "application/json"})
        request._read_bytes = b'{"sessionid":"ready"}'
        self.assertEqual(json.loads((await routes.interrupt_talk(request)).text)["code"], 0)
        avatar.flush_talk.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
