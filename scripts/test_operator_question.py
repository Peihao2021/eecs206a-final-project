"""A running job waits for the operator's answer; Stop releases the wait."""
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from domino.jobs import Job

QUESTION = {"title": "Please check block #5", "text": "...",
            "options": [{"value": "continue", "label": "continue"}, {"value": "stop", "label": "stop"}]}


class OperatorQuestion(unittest.TestCase):
    def wait_for_question(self, job):
        for _ in range(100):
            q = job.snapshot()["question"]
            if q is not None:
                return q
            time.sleep(0.01)
        self.fail("question never appeared")

    def run_ask(self, job):
        out = {}
        t = threading.Thread(target=lambda: out.setdefault("answer", job.ask(QUESTION)))
        t.start()
        return t, out

    def test_answer_releases_the_job(self):
        job = Job("real")
        t, out = self.run_ask(job)
        q = self.wait_for_question(job)
        self.assertFalse(job.answer("q-other", "continue"))      # stale question
        self.assertFalse(job.answer(q["id"], "jump"))            # not an offered option
        self.assertTrue(job.answer(q["id"], "continue"))
        t.join(2)
        self.assertEqual(out["answer"], "continue")
        self.assertIsNone(job.snapshot()["question"])
        self.assertFalse(job.answer(q["id"], "stop"))            # answered once

    def test_stop_releases_the_job(self):
        job = Job("real")
        t, out = self.run_ask(job)
        self.wait_for_question(job)
        job.stop_event.set()
        t.join(2)
        self.assertIsNone(out["answer"])
        self.assertIsNone(job.snapshot()["question"])


if __name__ == "__main__":
    unittest.main()
