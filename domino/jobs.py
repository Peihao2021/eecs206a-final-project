"""One background job at a time (simulation rollout, calibration, real execution) with a pollable log."""
from __future__ import annotations

import threading
import time
import traceback
from datetime import datetime


class Job:
    def __init__(self, kind: str, title: str = ""):
        self.id = f"{datetime.now():%Y%m%d_%H%M%S_%f}_{kind}"
        self.kind = kind
        self.title = title or kind
        self.state = "running"            # running | done | failed | stopped
        self.error = ""
        self.started = time.monotonic()
        self.ended: float | None = None
        self.stop_event = threading.Event()
        self.progress: dict = {}
        self.result: dict | None = None
        self._log: list[tuple[int, float, str]] = []
        self._lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.sink = None                  # optional callable(str): also write every log line somewhere
        self.question: dict | None = None # waiting for the operator: {id, title, text, options: [{value, label}]}
        self._answered = threading.Event()
        self._answer: str | None = None

    def log(self, text: str):
        with self._lock:
            self._log.append((len(self._log), time.monotonic() - self.started, str(text)))
        print(f"[{self.kind}] {text}", flush=True)
        if self.sink is not None:
            try:
                self.sink(f"[{self.kind}] {text}")
            except Exception:  # noqa: BLE001
                pass

    def set(self, **kw):
        with self._lock:
            self.progress.update(kw)

    def ask(self, question: dict) -> str | None:
        """Hold the job thread until the operator picks one of ``question['options']`` in the UI.
        Returns the chosen value, or None when the job is stopped meanwhile."""
        with self._lock:
            self._answer = None
            self._answered.clear()
            self.question = dict(question, id=f"q{time.monotonic_ns()}")
        try:
            while not self._answered.wait(0.2):
                if self.stop_event.is_set():
                    return None
            return self._answer
        finally:
            with self._lock:
                self.question = None

    def answer(self, question_id: str, choice: str) -> bool:
        with self._lock:
            q = self.question
            if q is None or q["id"] != question_id or choice not in [o["value"] for o in q["options"]]:
                return False
            self._answer = choice
            self._answered.set()
            return True

    def snapshot(self, since: int = 0) -> dict:
        with self._lock:
            return {
                "id": self.id, "kind": self.kind, "title": self.title, "state": self.state, "error": self.error,
                "elapsed": (self.ended or time.monotonic()) - self.started, "progress": dict(self.progress),
                "result": self.result, "question": self.question, "log": [{"i": i, "t": round(t, 1), "text": s} for i, t, s in self._log[since:]],
                "log_next": len(self._log),
            }


class Jobs:
    def __init__(self, on_finished=None, on_started=None):
        self.current: Job | None = None
        self._lock = threading.Lock()
        self.on_finished = on_finished
        self.on_started = on_started

    def busy(self) -> bool:
        job = self.current
        return job is not None and (job.state == "running" or (job.thread is not None and job.thread.is_alive()))

    def start(self, kind: str, fn, title: str = "", sink=None) -> Job:
        with self._lock:
            if self.busy():
                raise RuntimeError(f"'{self.current.title}' is still running - stop it first")
            job = Job(kind, title)
            job.sink = sink
            self.current = job
            if self.on_started is not None:
                self.on_started(job)
        job.log(f"== {job.title} ==") if sink is not None else None

        def run():
            try:
                fn(job)
                if job.state == "running":
                    job.state = "stopped" if job.stop_event.is_set() else "done"
            except Exception as e:                      # noqa: BLE001 - report everything to the UI
                job.error = str(e) or e.__class__.__name__
                job.state = "stopped" if job.stop_event.is_set() else "failed"
                job.log(f"ERROR: {job.error}")
                traceback.print_exc()
                if job.sink is not None:
                    try:
                        job.sink(traceback.format_exc())
                    except Exception:  # noqa: BLE001
                        pass
            finally:
                job.ended = time.monotonic()
                if self.on_finished is not None:
                    self.on_finished(job)

        job.thread = threading.Thread(target=run, name=f"job-{kind}", daemon=True)
        job.thread.start()
        return job

    def stop(self):
        job = self.current
        if job is not None and job.state == "running":
            job.stop_event.set()
            job.log("stop requested")
