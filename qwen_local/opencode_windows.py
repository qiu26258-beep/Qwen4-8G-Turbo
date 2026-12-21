"""Track one launcher per OpenCode session, including abrupt terminal exits."""
import os
import time
import threading
from contextlib import contextmanager
from pathlib import Path

import psutil

DIRECTORY = Path(__file__).resolve().parents[1] / "runtime" / "opencode"


@contextmanager
def window(port, root=DIRECTORY):
    directory = root / str(port)
    directory.mkdir(exist_ok=True, parents=True)
    # The service consumes the marker. Do not unlink it in the launcher:
    # even a very short command must be observable on the next service tick.
    marker = directory / f"{os.getpid()}-{round(psutil.Process().create_time()*1000)}.window"
    marker.touch()
    try:
        yield
    finally:
        try:
            marker.rename(marker.with_suffix(".closed"))
        except OSError:
            pass  # Process identity also covers Ctrl+C, crashes and window close.


@contextmanager
def startup_lock(port):
    """Serialize cold starts on Windows. Never lock the interactive session."""
    if os.name != "nt":
        yield
        return
    import msvcrt
    with (DIRECTORY / str(port) / "startup.lock").open("a+b") as stream:
        stream.seek(0)
        deadline = time.monotonic() + 360
        while True:
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise TimeoutError("Timed out waiting for model startup")
                time.sleep(0.25)
        try:
            yield
        finally:
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def cli_running():
    """Count interactive clients for tagged requests from the shared CLI server."""
    user = psutil.Process().username()
    for proc in psutil.process_iter(["name"]):
        if (proc.info["name"] or "").lower() not in ("opencode.exe", "opencode"):
            continue
        try:
            if proc.username() != user:
                continue
            args = proc.cmdline()[1:]
            if not args or args[0] not in ("serve", "service", "models", "reload"):
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return False


class Windows:
    def __init__(self, port, root=DIRECTORY):
        self.directory = root / str(port)
        self.pending = False
        self.since = None
        self.cli = threading.Event()

    def due(self):
        """Wait two seconds for a new window, and retain pending work while busy."""
        live = False
        if self.cli.is_set():
            if cli_running():
                self.since = None
                return False
            self.cli.clear()
            self.pending = True
        try:
            for path in self.directory.iterdir() if self.directory.is_dir() else ():
                if path.suffix not in (".window", ".closed"):
                    continue
                try:
                    pid, created = map(int, path.stem.split("-"))
                except ValueError:
                    continue
                if path.suffix == ".window":
                    try:
                        if round(psutil.Process(pid).create_time()*1000) == created:
                            live = True
                            continue
                    except psutil.NoSuchProcess:
                        pass
                    except psutil.AccessDenied:
                        live = True
                        continue
                path.unlink(missing_ok=True)
                self.pending = True
        except OSError:
            return False
        if live or not self.pending:
            self.since = None
            return False
        if self.since is None:
            self.since = time.monotonic()
        return time.monotonic() - self.since >= 2

    def release_if_idle(self, service):
        if not self.due() or not service.dispatch.maintenance():
            return
        try:
            if not self.due():
                return
            if service.worker.proc:
                service.worker.close()
                print("Last OpenCode window closed, unloaded Qwen worker", flush=True)
            self.pending = False
            self.since = None
        finally:
            service.gate.release()
