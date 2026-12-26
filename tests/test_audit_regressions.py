"""Regression coverage for audit-found bugs outside the original HUD suite."""
import json
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock, patch

import listener
import main
import vision_tracker
from webui import HUD_HOST, HudHandler, WebBridge


class VisionPublishCliTests(unittest.TestCase):
    def test_web_publish_flag_is_accepted(self):
        args = vision_tracker.parse_args(["--web-publish", "--web-port", "8765"])
        self.assertTrue(args.web_publish)
        self.assertEqual(args.web_port, 8765)
        self.assertEqual(args.web_host, vision_tracker.WEB_HOST_DEFAULT)

    def test_web_publish_defaults_off(self):
        args = vision_tracker.parse_args([])
        self.assertFalse(args.web_publish)


class ListenerQueueTests(unittest.TestCase):
    def test_consumer_receives_every_pending_utterance(self):
        engine = listener.ListenerEngine(enable_stt=False)
        first = listener.Utterance(
            text="first turn", started_at=1.0, finished_at=2.0,
            audio_s=1.2, transcribe_ms=10, seq=1)
        second = listener.Utterance(
            text="second turn", started_at=3.0, finished_at=4.0,
            audio_s=1.4, transcribe_ms=11, seq=2)
        with engine._latest_cond:
            engine._pending.append(first)
            engine._pending.append(second)
            engine._latest = second
            engine._latest_cond.notify_all()

        got_first = engine.get_latest_utterance(timeout=0.2)
        got_second = engine.get_latest_utterance(timeout=0.2)
        self.assertIs(got_first, first)
        self.assertIs(got_second, second)
        self.assertIsNone(engine.get_latest_utterance(timeout=0.05))


class OrchestratorClockAndNoLlmTests(unittest.TestCase):
    def test_no_llm_setup_does_not_require_tts(self):
        args = main.build_arg_parser().parse_args(["--no-llm"])
        orch = main.Orchestrator(args)
        engine = MagicMock()
        engine.threshold = 0.0
        with patch.object(main, "banner"), \
                patch.object(orch, "_subscribe_ui"), \
                patch.object(orch, "_start_web_ui"), \
                patch.object(orch, "_bind_web_engine"), \
                patch.object(main, "ListenerEngine", return_value=engine), \
                patch.object(main, "Speaker") as speaker_cls:
            orch.setup()
        speaker_cls.assert_not_called()
        self.assertIsNone(orch.speaker)
        engine.start.assert_called_once()

    def test_latency_uses_monotonic_utterance_clock(self):
        source = Path("main.py").read_text(encoding="utf-8")
        self.assertIn("time.monotonic() - utt.finished_at", source)
        self.assertNotIn("time.perf_counter() - utt.finished_at", source)
        self.assertIn("t_speak = time.monotonic()", source)

    def test_acknowledge_resolves_without_dropping_inflight_speech(self):
        args = main.build_arg_parser().parse_args(["--no-llm"])
        orch = main.Orchestrator(args)
        orch.web = WebBridge()
        orch.web.set_question("Why is the marginal in the denominator?")
        before = orch._ignore_before
        stop = orch._hud_action("acknowledge")
        self.assertFalse(stop)
        self.assertIsNone(orch.web.snapshot()["question"])
        self.assertEqual(orch._ignore_before, before)


class HudKeepAliveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bridge = WebBridge()
        cls.httpd = ThreadingHTTPServer((HUD_HOST, 0), HudHandler)
        cls.httpd.daemon_threads = True
        cls.httpd.bridge = cls.bridge
        cls.worker = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.worker.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.worker.join(timeout=3)

    def test_unknown_post_does_not_desync_keepalive(self):
        conn = HTTPConnection(HUD_HOST, self.httpd.server_port, timeout=3)
        try:
            body = json.dumps({"action": "stop"}).encode("utf-8")
            conn.request(
                "POST", "/api/does-not-exist", body=body,
                headers={"Content-Type": "application/json",
                         "Content-Length": str(len(body))})
            first = conn.getresponse()
            self.assertEqual(first.status, 404)
            first.read()

            conn.request("GET", "/api/health")
            second = conn.getresponse()
            payload = json.loads(second.read().decode("utf-8"))
            self.assertEqual(second.status, 200)
            self.assertTrue(payload["ok"])
        finally:
            conn.close()

    def test_acknowledge_action_is_accepted(self):
        conn = HTTPConnection(HUD_HOST, self.httpd.server_port, timeout=3)
        try:
            body = json.dumps({"action": "acknowledge"}).encode("utf-8")
            conn.request(
                "POST", "/api/action", body=body,
                headers={"Content-Type": "application/json",
                         "Content-Length": str(len(body))})
            resp = conn.getresponse()
            payload = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resp.status, 200)
            self.assertEqual(payload["action"], "acknowledge")
            self.assertEqual(self.bridge.wait_action(timeout=0.2), "acknowledge")
        finally:
            conn.close()


class HudShortcutContractTests(unittest.TestCase):
    def test_documented_shortcuts_are_wired(self):
        html = Path("hud.html").read_text(encoding="utf-8")
        self.assertIn("send('acknowledge')", html)
        self.assertIn("k === 'escape'", html)
        self.assertIn("k === 'f'", html)
        self.assertIn("send('toggle_mute')", html)
        self.assertNotIn("k === 'm' || ev.code === 'Space'", html)
        self.assertIn("clearFeed();\n      clearErrors();", html)
        self.assertNotIn("hideAlert(7000)", html)


if __name__ == "__main__":
    unittest.main()
