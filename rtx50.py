"""Windows SM120 setup and loopback-only OpenCode launcher."""
import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path

from qwen_local import lowbit_engine as engine
from qwen_local.opencode_windows import startup_lock, window
from setup_tools.build_sm120 import ROOT, WORK, build

PACK = "TRIPqing/Qwen4-8G-Turbo-Win64/resolve/b2b2b0f5c172d74ecf44db8c5e983099e8055d35"
PLE = ("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/"
       "38e9fe264223145a2c0b52e77d569da0a1161e9f/ngram/")
KEY = ROOT / "config/key.local.txt"
CONFIG = ROOT / "config/opencode.local.json"
MODEL = "Qwen4-35B-A3B"
PORT = int(os.getenv("RTX50_PORT", "8051"))
ENDPOINT = f"http://127.0.0.1:{PORT}"


def sources():
    for path, sha in engine.production_files():
        if path == engine.LOCAL_ENGINE:
            continue
        remote = PLE + path.name if path == engine.model_path("ple") else (
            PACK + "/" + path.relative_to(ROOT).as_posix()
        )
        yield remote, path, sha


def fetch():
    from setup_tools.fetch_sm120 import fetch_file

    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    if not endpoint.startswith("https://"):
        raise ValueError("HF_ENDPOINT must use HTTPS")
    for remote, path, sha in sources():
        fetch_file(endpoint + "/" + remote, path, sha)


def configure():
    if not KEY.exists():
        with KEY.open("x", encoding="ascii") as stream:
            stream.write("sk-qwen4-" + secrets.token_urlsafe(32))
    key = KEY.read_text(encoding="utf-8-sig").strip()
    if not key:
        raise ValueError(f"Empty key: {KEY}")
    for name in list(os.environ):
        if name.startswith("QWEN_"):
            del os.environ[name]
    os.environ.update(QWEN_API_KEY=key, QWEN_HOST="127.0.0.1", QWEN_PORT=str(PORT),
                      QWEN_LOCAL_ENDPOINT=ENDPOINT, QWEN_THREADS="16",
                      QWEN_VRAM_RESERVE_MIB="896")
    provider = {
        "name": "Qwen4 SM120",
        "headers": {"X-Qwen-Client": "opencode"},
        "package": "@opencode/ai/providers/openai-compatible/responses",
        "settings": {
            "baseURL": ENDPOINT + "/v1", "apiKey": "{file:" + KEY.as_posix() + "}",
            "transport": "http", "headerTimeout": 1800000, "chunkTimeout": 1800000,
        },
        "models": {MODEL: {
            "name": "Qwen4 Local 256K", "limit": {"context": 262144, "output": 16384},
            "capabilities": {"tools": True, "input": ["text"], "output": ["text"]},
            "body": {"reasoning": {"effort": "low"}, "store": False},
        }},
    }
    name = "qwen-sm120/" + MODEL
    CONFIG.write_text(json.dumps({
        "$schema": "https://opencode.ai/config.json", "model": name, "small_model": name,
        "providers": {"qwen-sm120": provider},
    }, indent=2), encoding="utf-8")


def service(*args):
    subprocess.run([sys.executable, "-X", "utf8", "local.py", *args], cwd=ROOT, check=True)


def start():
    import local
    service("start", "--context", "262144", "--parallel", "1", "--idle-seconds", "900")
    if not local.STATE.exists():
        raise RuntimeError("Port 8051 is already in use by another service.")
    admin = local.management_state()["admin"]
    for _ in range(180):
        status = local.get("/health", admin) or {}
        if status.get("loaded") and status.get("state") in ("ready", "generating"):
            if status.get("max_context") != 262144:
                raise RuntimeError("Stop the old service before switching to 256K.")
            return
        if status.get("state") == "idle":
            local.get("/warm", admin, timeout=300)
        time.sleep(1)
    raise RuntimeError("Check runtime/server.log")


def opencode(project, prompt):
    exe = shutil.which("opencode.exe")
    if not exe and (shim := shutil.which("opencode.cmd")):
        binary = Path(shim).parent / "node_modules/@opencode/cli/bin/opencode.exe"
        exe = str(binary) if binary.is_file() else None
    if not exe:
        raise RuntimeError("Install @opencode/cli and reopen PowerShell.")
    if not project.is_dir():
        raise ValueError(f"Missing project folder: {project}")
    with window(PORT):
        with startup_lock(PORT):
            start()
        return run_client(exe, project, prompt)


def run_client(exe, project, prompt):
    env = dict(os.environ, OPENCODE_CONFIG=str(CONFIG))
    env.pop("QWEN_API_KEY", None)
    args = ["run", "--standalone", "--model", "qwen-sm120/" + MODEL, prompt] if prompt else ["--standalone"]
    return subprocess.call([exe, *args], cwd=project, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "fetch", "check", "start", "status", "stop", "opencode"])
    parser.add_argument("project", nargs="?", type=Path)
    parser.add_argument("--prompt")
    args = parser.parse_args()
    if args.action == "build":
        build()
    elif args.action == "fetch":
        fetch()
    else:
        configure()
        if args.action not in ("stop", "status") and not (WORK / "build-sm120.json").is_file():
            raise RuntimeError("Run python rtx50.py build first.")
        if args.action == "opencode":
            if not args.project:
                parser.error("opencode requires a project folder")
            return opencode(args.project.resolve(), args.prompt)
        if args.action == "start":
            start()
        elif args.action == "check":
            service("check", "--full", "--context", "262144")
        else:
            service(args.action)


if __name__ == "__main__":
    sys.exit(main())
