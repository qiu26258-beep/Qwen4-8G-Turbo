"""OpenCode launch lifetimes, including Ctrl+C and process identity reuse."""
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from qwen_local.opencode_windows import Windows, window


class LifetimeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.watch = Windows(8051, self.root)
        self.gate = threading.Lock()
        self.busy = False
        self.worker = Mock(proc=True)
        self.service = SimpleNamespace(
            worker=self.worker, gate=self.gate,
            dispatch=SimpleNamespace(maintenance=lambda: not self.busy and self.gate.acquire(False)),
        )

    def tick(self, now):
        with patch("qwen_local.opencode_windows.time.monotonic", return_value=now):
            self.watch.release_if_idle(self.service)
        self.assertFalse(self.gate.locked())

    def test_short_command_and_busy_queue(self):
        with window(8051, self.root):
            pass
        self.tick(1)
        self.busy = True
        self.tick(4)
        self.worker.close.assert_not_called()
        self.busy = False
        self.tick(5)
        self.tick(9)
        self.worker.close.assert_called_once()

    def test_other_port_and_no_client_do_nothing(self):
        with window(8052, self.root):
            pass
        self.tick(1)
        self.tick(6)
        self.worker.close.assert_not_called()

    def test_abrupt_exit_with_another_window(self):
        with window(8051, self.root):
            subprocess.run([sys.executable, "-c",
                "from qwen_local.opencode_windows import window; import os,sys; from pathlib import Path\n"
                "with window(8051,Path(sys.argv[1])): os._exit(0)", str(self.root)], check=True)
            self.tick(1)
            self.tick(5)
            self.worker.close.assert_not_called()
        self.tick(6)
        self.tick(9)
        self.worker.close.assert_called_once()

    def test_pid_reuse_and_reopen(self):
        self.watch.directory.mkdir()
        (self.watch.directory / f"{os.getpid()}-1.window").touch()
        self.tick(0)
        with window(8051, self.root):
            self.tick(1)
            self.tick(4)
            self.worker.close.assert_not_called()
        self.tick(5)
        self.tick(8)
        self.worker.close.assert_called_once()

    def test_tagged_cli_without_launcher(self):
        self.watch.cli.set()
        with patch("qwen_local.opencode_windows.cli_running", return_value=True):
            self.tick(1)
            self.tick(4)
            self.worker.close.assert_not_called()
        with patch("qwen_local.opencode_windows.cli_running", return_value=False):
            self.tick(5)
            self.tick(8)
        self.worker.close.assert_called_once()

    def test_background_service_does_not_hold_model(self):
        from qwen_local.opencode_windows import cli_running
        import psutil
        proc = Mock(info={"name": "opencode.exe"})
        proc.username.return_value = psutil.Process().username()
        with patch("psutil.process_iter", return_value=[proc]):
            proc.cmdline.return_value = ["opencode.exe", "serve", "--service"]
            self.assertFalse(cli_running())
            proc.cmdline.return_value = ["opencode.exe", "run", "hello"]
            self.assertTrue(cli_running())
