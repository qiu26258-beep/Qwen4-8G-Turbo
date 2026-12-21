"""Build the pinned PolyStrata engine for Windows x64 and SM120."""
import hashlib
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".rtx50"
CUDA = WORK / "cuda"
SRC = WORK / "PolyStrata"
BUILD = WORK / "build"
REDIST = "https://developer.download.nvidia.com/compute/cuda/redist/"
MANIFEST_SHA = "a4cd46534f04a2be56e57a0300012b584276e8783333663ee56c9e8457a02783"
SOURCE_SHA = "a99def0bd7ca235da0403f07218f44ec084b00369b459bec58aee806815d85ad"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url, path, expected):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if digest(path) == expected:
            print("verified", path.name, flush=True)
            return
        raise ValueError(f"Existing file has unexpected SHA-256: {path}")
    part = path.with_name(path.name + ".part")
    print("fetch", path.name, flush=True)
    subprocess.run(["curl.exe", "-fL", "--retry", "5", "--retry-delay", "3",
                    "--connect-timeout", "30", "-C", "-", "-o", str(part), url], check=True)
    if digest(part) != expected:
        raise ValueError(f"SHA-256 mismatch. Move this partial download aside and retry: {part}")
    part.replace(path)


def toolkit():
    manifest = WORK / "cuda.json"
    download(REDIST + "redistrib_13.2.1.json", manifest, MANIFEST_SHA)
    packages = json.loads(manifest.read_bytes())
    for name in ("cuda_cccl", "cuda_crt", "cuda_cudart", "cuda_nvcc", "libnvvm", "libcublas"):
        entry = packages[name]["windows-x86_64"]
        archive = WORK / (name + ".zip")
        download(REDIST + entry["relative_path"], archive, entry["sha256"])
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                member.filename = member.filename.partition("/")[2]
                if member.filename:
                    z.extract(member, CUDA)


def build():
    info_path = ROOT / "native/build-info.json"
    info = json.loads(info_path.read_bytes())
    patch = ROOT / info["patch_path"]
    if digest(patch) != info["patch_sha256"]:
        raise ValueError("Unexpected native patch. Clone with core.autocrlf=false.")
    if (ROOT / "runtime/service.json").exists():
        raise RuntimeError("Stop this checkout’s service before building: python rtx50.py stop")
    toolkit()
    archive = WORK / "engine.tar.gz"
    download("https://codeload.github.com/simplexai-labs/PolyStrata/tar.gz/" + info["upstream"],
             archive, SOURCE_SHA)
    SRC.mkdir(exist_ok=True)
    if not (SRC / ".patched").exists():
        subprocess.run(["tar.exe", "-xf", archive, "-C", SRC, "--strip-components=1"], check=True)
        subprocess.run(["git", "init", "-q"], cwd=SRC, check=True)
        subprocess.run(["git", "apply", str(patch)], cwd=SRC, check=True)
        (SRC / ".patched").write_text(info["patch_sha256"])
    if (SRC / ".patched").read_text() != info["patch_sha256"]:
        raise ValueError("Patch changed. Start from a clean .rtx50 directory.")
    vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    vs = subprocess.check_output([vswhere, "-latest", "-products", "*", "-requires",
        "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath",
        "-utf8"], encoding="utf-8").strip()
    if not vs:
        raise RuntimeError("Install Visual Studio C++ x64 build tools.")
    env = dict(os.environ, CUDA_PATH=str(CUDA), VSROOT=vs)
    subprocess.run(["cmd.exe", "/d", "/c", "setup_tools\\build_sm120.cmd"],
                   cwd=ROOT, env=env, check=True)
    target = ROOT / info["installed_path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    for name in ("cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll"):
        shutil.copy2(CUDA / "bin/x64" / name, target.parent / name)
    shutil.copy2(BUILD / "strata-poly.exe", target)
    # Keep the upstream SM89 filename for the existing loader. Record only the local build.
    local = {"target_arch": "sm_120", "cuda_version": "13.2.1", "upstream": info["upstream"],
             "installed_path": info["installed_path"], "installed_sha256": digest(target)}
    (WORK / "build-sm120.json").write_text(json.dumps(local, indent=2), encoding="utf-8")
    print("SM120", local["installed_sha256"])


if __name__ == "__main__":
    build()
