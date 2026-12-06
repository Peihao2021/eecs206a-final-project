"""Exercise the camera preview when the client disconnects before a camera frame arrives."""
import asyncio
from pathlib import Path
import sys
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from domino.server import _mjpeg
from domino.video import LiveFeed


class CameraStreamTest(unittest.IsolatedAsyncioTestCase):
    async def test_disconnect_while_waiting_for_first_frame(self):
        waiting = threading.Event()

        class IdleFeed(LiveFeed):
            def wait_next(self, last_n, timeout):
                waiting.set()
                return super().wait_next(last_n, timeout)

        feed = IdleFeed()
        disconnect = asyncio.Event()

        async def receive():
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            pass

        scope = {"type": "http", "asgi": {"spec_version": "2.3"}}
        request = asyncio.create_task(_mjpeg(feed)(scope, receive, send))
        try:
            self.assertTrue(await asyncio.to_thread(waiting.wait, 2))
            disconnect.set()
            done, _ = await asyncio.wait([request], timeout=1)
            self.assertIn(request, done, "disconnected preview still waiting for a camera frame")
        finally:
            feed.push_jpeg(b"cleanup")
            await asyncio.wait_for(request, 2)

    async def test_delivers_existing_and_next_frame_once(self):
        feed = LiveFeed()
        feed.push_jpeg(b"first")
        stream = _mjpeg(feed).body_iterator
        try:
            self.assertTrue((await asyncio.wait_for(anext(stream), 2)).endswith(b"first\r\n"))
            second = asyncio.create_task(anext(stream))
            done, _ = await asyncio.wait([second], timeout=0.05)
            self.assertFalse(done)
            feed.push_jpeg(b"second")
            self.assertTrue((await asyncio.wait_for(second, 2)).endswith(b"second\r\n"))
        finally:
            await stream.aclose()


if __name__ == "__main__":
    unittest.main()
