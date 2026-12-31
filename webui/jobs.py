"""Reconnectable background JobManager for WebUI CLI subprocesses."""
from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import bridge


class JobConflictError(RuntimeError):
    """Raised when a caller attempts to launch a job while one is already running."""


@dataclass
class JobRecord:
    id: int
    kind: str  # "quantize" | "compare" | "weight-compare"
    argv: list[str]
    meta: dict[str, Any]
    proc: subprocess.Popen[str]
    cleanup: tempfile.TemporaryDirectory | None = None
    on_complete: Callable[[JobRecord], None] | None = None
    status: str = "running"  # "running" | "done" | "cancelled" | "error"
    started_at: float = field(default_factory=time.time)
    started_mono: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    finished_mono: float | None = None
    exit_code: int | None = None
    cancel_requested: bool = False
    kill_timer: threading.Timer | None = None
    progress: dict[str, Any] | None = None
    events: deque[tuple[int, str, str]] = field(default_factory=lambda: deque(maxlen=5000))
    next_seq: int = 1
    subscribers: set[queue.Queue[tuple[int, str, str] | None]] = field(default_factory=set)

    def snapshot(self) -> dict[str, Any]:
        end_mono = self.finished_mono if self.finished_mono is not None else time.monotonic()
        return {
            "active": self.status == "running",
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_s": round(max(0.0, end_mono - self.started_mono), 1),
            "exit_code": self.exit_code,
            "argv": self.argv,
            "meta": self.meta,
            "progress": self.progress,
            "last_seq": self.next_seq - 1,
        }


class JobManager:
    """Runs at most one CLI subprocess in the background and fans out SSE events."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_id = 1
        self._current: JobRecord | None = None
        self._history: dict[int, JobRecord] = {}

    @property
    def current(self) -> JobRecord | None:
        with self._lock:
            return self._current

    def get(self, job_id: int | None = None) -> JobRecord | None:
        """Look up a job by explicit *job_id*, or return the latest job when None."""
        with self._lock:
            if job_id is None:
                return self._current
            return self._history.get(job_id)

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            if self._current is None:
                return {"active": False, "status": "idle", "id": None, "kind": None}
            return self._current.snapshot()

    def start(
        self,
        kind: str,
        argv: list[str],
        cwd: Path,
        env: dict[str, str],
        *,
        meta: dict[str, Any] | None = None,
        cleanup: tempfile.TemporaryDirectory | None = None,
        on_complete: Callable[[JobRecord], None] | None = None,
    ) -> JobRecord:
        with self._lock:
            if self._current is not None and self._current.status == "running":
                if cleanup is not None:
                    cleanup.cleanup()
                raise JobConflictError("a run is already in progress")
            popen_kw: dict[str, Any] = {
                "cwd": cwd,
                "env": env,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "bufsize": 1,
            }
            if os.name == "posix":
                popen_kw["start_new_session"] = True
            elif os.name == "nt" and hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
                popen_kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            try:
                proc = subprocess.Popen(argv, **popen_kw)
            except OSError:
                if cleanup is not None:
                    cleanup.cleanup()
                raise
            job_id = self._next_id
            self._next_id += 1
            job = JobRecord(
                id=job_id,
                kind=kind,
                argv=list(argv),
                meta=dict(meta or {}),
                proc=proc,
                cleanup=cleanup,
                on_complete=on_complete,
            )
            self._emit_locked(job, "cmd", json.dumps({"argv": job.argv, "kind": job.kind, "id": job.id}))
            if job.meta:
                self._emit_locked(job, "meta", json.dumps(job.meta))
            self._current = job
            self._history[job.id] = job
            if len(self._history) > 16:
                for old_id in list(self._history):
                    if len(self._history) <= 16:
                        break
                    old_job = self._history[old_id]
                    if old_job is not self._current and old_job.status != "running":
                        del self._history[old_id]

        t = threading.Thread(target=self._pump, args=(job,), name=f"job-{job.id}", daemon=True)
        t.start()
        return job

    def _emit_locked(self, job: JobRecord, event: str, data: str) -> None:
        seq = job.next_seq
        job.next_seq += 1
        item = (seq, event, data)
        job.events.append(item)
        for q in list(job.subscribers):
            try:
                q.put_nowait(item)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(item)
                except queue.Empty:
                    pass

    def _emit_log_locked(self, job: JobRecord, line: str, *, replace: bool = False) -> None:
        seq = job.next_seq
        job.next_seq += 1
        data = json.dumps(line)
        if replace:
            for idx in range(len(job.events) - 1, -1, -1):
                if job.events[idx][1] == "log":
                    job.events[idx] = (seq, "log", data)
                    break
            else:
                job.events.append((seq, "log", data))
            live_item = (seq, "log_replace", data)
        else:
            live_item = (seq, "log", data)
            job.events.append(live_item)
        for q in list(job.subscribers):
            try:
                q.put_nowait(live_item)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(live_item)
                except queue.Empty:
                    pass

    def _pump(self, job: JobRecord) -> None:
        exit_code = -1
        try:
            stream = job.proc.stdout
            if stream is not None and hasattr(stream, "reconfigure"):
                try:
                    stream.reconfigure(newline="")
                except Exception:
                    pass
            pending_cr = False
            for raw in stream or []:
                ends_cr = raw.endswith("\r") and not raw.endswith("\r\n")
                line = raw.rstrip("\r\n")
                if line.startswith("PROGRESS "):
                    try:
                        obj = json.loads(line[len("PROGRESS "):])
                        norm = bridge.normalize_progress(obj)
                        pending_cr = False
                        with self._lock:
                            job.progress = norm
                            self._emit_locked(job, "progress", json.dumps(norm))
                        continue
                    except json.JSONDecodeError:
                        pass
                if ends_cr:
                    if not line:
                        continue
                    with self._lock:
                        self._emit_log_locked(job, line, replace=pending_cr)
                    pending_cr = True
                    continue
                if pending_cr:
                    pending_cr = False
                    if not line:
                        continue
                    with self._lock:
                        self._emit_log_locked(job, line, replace=True)
                    continue
                with self._lock:
                    self._emit_log_locked(job, line, replace=False)
            exit_code = job.proc.wait()
        except Exception as exc:
            with self._lock:
                self._emit_locked(job, "log", json.dumps(f"[webui] reader error: {exc}"))
            try:
                exit_code = job.proc.wait()
            except Exception:
                exit_code = -1
        finally:
            if job.cleanup is not None:
                try:
                    job.cleanup.cleanup()
                except OSError:
                    pass
                job.cleanup = None
            with self._lock:
                if job.kill_timer is not None:
                    job.kill_timer.cancel()
                    job.kill_timer = None
                job.exit_code = exit_code
                job.finished_at = time.time()
                job.finished_mono = time.monotonic()
                if job.cancel_requested:
                    job.status = "cancelled"
                elif exit_code == 0:
                    job.status = "done"
                else:
                    job.status = "error"
                cb = job.on_complete
                job.on_complete = None
            if cb is not None:
                try:
                    cb(job)
                except Exception:
                    pass
            with self._lock:
                done_payload = json.dumps({
                    "exit_code": exit_code,
                    "status": job.status,
                    "kind": job.kind,
                    "id": job.id,
                    **job.meta,
                })
                self._emit_locked(job, "done", done_payload)
                for q in list(job.subscribers):
                    try:
                        q.put_nowait(None)
                    except queue.Full:
                        pass
                job.subscribers.clear()

    def subscribe(
        self, job: JobRecord, after_seq: int = 0
    ) -> tuple[list[tuple[int, str, str]], queue.Queue[tuple[int, str, str] | None] | None]:
        """Atomically snapshot buffered events > *after_seq* and attach a live queue if running."""
        with self._lock:
            backlog = [ev for ev in job.events if ev[0] > after_seq]
            if job.status != "running":
                return backlog, None
            q: queue.Queue[tuple[int, str, str] | None] = queue.Queue(maxsize=4096)
            job.subscribers.add(q)
            return backlog, q

    def unsubscribe(self, job: JobRecord, q: queue.Queue[tuple[int, str, str] | None] | None) -> None:
        if q is None:
            return
        with self._lock:
            job.subscribers.discard(q)

    @staticmethod
    def _signal_proc(proc: subprocess.Popen[str], *, force: bool = False) -> None:
        if proc.poll() is not None:
            return
        if os.name == "posix":
            sig = signal.SIGKILL if force else signal.SIGTERM
            try:
                os.killpg(proc.pid, sig)
                return
            except OSError:
                pass
        elif os.name == "nt":
            if not force and hasattr(signal, "CTRL_BREAK_EVENT"):
                # Send CTRL_BREAK_EVENT to the CREATE_NEW_PROCESS_GROUP tree and return
                # without falling back to `proc.terminate()` (which only kills the parent
                # and orphans child GPU workers before the 3s force-kill timer fires).
                try:
                    proc.send_signal(signal.CTRL_BREAK_EVENT)
                    return
                except OSError:
                    pass
            # Force-kill the full child process tree on Windows so multi-GPU workers don't orphan VRAM.
            try:
                res = subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5.0,
                    check=False,
                )
                if res.returncode == 0 or proc.poll() is not None:
                    return
            except (OSError, subprocess.SubprocessError):
                pass
        try:
            if force:
                proc.kill()
            else:
                proc.terminate()
        except OSError:
            pass

    def cancel(self) -> tuple[bool, str | None]:
        with self._lock:
            job = self._current
            if job is None or job.status != "running" or job.proc.poll() is not None:
                return False, "no process running"
            job.cancel_requested = True
            proc = job.proc
            if job.kill_timer is not None:
                job.kill_timer.cancel()
        self._signal_proc(proc, force=False)

        def _kill() -> None:
            try:
                self._signal_proc(proc, force=True)
            except Exception:
                pass

        # Give parent processes enough headroom to finish multi-GPU `terminate_workers()`
        # (1.5s shared grace + 0.5s reap) and clean up temp shard dirs before force-killing.
        timer = threading.Timer(5.0, _kill)
        timer.daemon = True
        with self._lock:
            if job.status == "running" and proc.poll() is None:
                job.kill_timer = timer
                timer.start()
        return True, None

    def kill_active(self) -> None:
        with self._lock:
            job = self._current
            if job is not None and job.kill_timer is not None:
                job.kill_timer.cancel()
                job.kill_timer = None
            proc = job.proc if (job is not None and job.status == "running") else None
        if proc is not None and proc.poll() is None:
            try:
                self._signal_proc(proc, force=True)
            except Exception:
                pass
