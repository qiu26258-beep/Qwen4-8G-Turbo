"""Fork: verify local SM120 builds using their own SHA-256 manifest."""

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from setup_tools.fetch import ROOT as TOKENIZER_DIR
from setup_tools.fetch_lowbit import BASE, FILES, HERETIC_DIR, HERETIC_REVISION

POLY = BASE / "poly"
TN = BASE / "tn" / "llama.cpp" / "build" / "bin"
IS_WINDOWS = os.name == "nt"
EXE = ".exe" if IS_WINDOWS else ""
LOCAL_ENGINE = POLY / f"qwen4-sm89{EXE}"
VISION_ENGINE = POLY / f"strata-vision{EXE}"
MAX_CONTEXT = 1048576
DEFAULT_CONTEXT = 262144
CONTEXT_CONFIG_FILE = Path(__file__).resolve().parents[1] / "config" / "context.txt"
EDITION = json.loads(Path(__file__).with_name("edition.json").read_bytes())["edition"]
if EDITION not in ("original", "heretic-v3"):
    raise ValueError("Unknown model edition")
COMMUNITY = EDITION == "heretic-v3"
DEFAULT_PROFILE = POLY / "profiles" / ("heretic-v3-q4k-pure.prof" if COMMUNITY else "qwen4exp-40x256.prof")
DEFAULT_PLE_CACHE = POLY / "ple-cache-q4k.bin"
QUANTIZATION = "Q4_K_Pure" if COMMUNITY else "UD-Q4_K_M"
REVISION = HERETIC_REVISION if COMMUNITY else "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
WEIGHT_SOURCE = "heretic" if COMMUNITY else "q4"
PACKAGE_PLE = "iq4_nl"
# The published IQ4_NL second shard stays the package identity. Serving reads the
# same n-gram table at Q8_0: 7.58% -> 0.53% row error vs BF16, and each 136 B row
# is still one 4 KiB direct read, so the SSD request rate is unchanged.
SERVING_PLE = "q8_0"
PLE_CACHE = {
    PACKAGE_PLE: DEFAULT_PLE_CACHE,
    SERVING_PLE: POLY / "ple-cache-q8.bin",
    "q8": POLY / "ple-cache-q8.bin",
    "bf16": POLY / "ple-cache-bf16.bin",
}


def load_context_config(path: Path | None = None, *, default: int = DEFAULT_CONTEXT) -> int:
    """Read the configured context length from config/context.txt (re-read on every restart)."""
    target = Path(path) if path is not None else CONTEXT_CONFIG_FILE
    if not target.is_file():
        return default
    values: list[str] = []
    for line in target.read_text(encoding="utf-8-sig").splitlines():
        clean = line.split("#", 1)[0].strip()
        if clean:
            values.append(clean)
    if not values:
        return default
    if len(values) != 1:
        raise ValueError(f"Expected a single context length value in {target}, got {len(values)} lines.")
    return parse_context_value(values[0], source=str(target))


def parse_context_value(raw_value: str, *, source: str = "configuration") -> int:
    """Parse and validate a context length token string (integer, 0=1M, or K/M shorthand)."""
    raw = str(raw_value).replace(",", "").replace("_", "").strip().lower()
    if raw.endswith("m") and raw[:-1].isdigit():
        value = int(raw[:-1]) * 1024 * 1024
    elif raw.endswith("k") and raw[:-1].isdigit():
        value = int(raw[:-1]) * 1024
    else:
        try:
            value = int(raw)
        except ValueError as exc:
            raise ValueError(
                f"Invalid context length {raw_value!r} in {source}. "
                f"Use an integer between 8192 and {MAX_CONTEXT}, 0 for 1M, or shorthand like 256k / 1m."
            ) from exc
    if value < 0 or (value and not 8192 <= value <= MAX_CONTEXT):
        raise ValueError(
            f"Context length {value} in {source} is out of range. "
            f"Use 0 (for {MAX_CONTEXT}) or an integer between 8192 and {MAX_CONTEXT}."
        )
    return value


def resolve_context(explicit: int | None = None, *, path: Path | None = None) -> tuple[int, str]:
    """Resolve context length with precedence: explicit CLI flag > config/context.txt > QWEN_CONTEXT > default."""
    if explicit is not None:
        return parse_context_value(str(explicit), source="--context"), "cli"
    target = Path(path) if path is not None else CONTEXT_CONFIG_FILE
    if target.is_file():
        return load_context_config(target, default=DEFAULT_CONTEXT), str(target)
    env_raw = os.getenv("QWEN_CONTEXT", "").strip()
    if env_raw:
        return parse_context_value(env_raw, source="QWEN_CONTEXT"), "env"
    return DEFAULT_CONTEXT, "default"


def kv_format(context, backend="q4"):
    return "q8_0"


def setup_production():
    """Fence off experimental overrides from the production inference server."""
    keep = {
        "QWEN_LOCAL_ADMIN",
        "QWEN_LOCAL_KEY",
        "QWEN_API_KEY",
        "QWEN_API_KEYS",
        "QWEN_API_KEYS_FILE",
        "QWEN_HOST",
        "QWEN_PORT",
        "QWEN_ALLOWED_HOSTS",
        "QWEN_CORS_ORIGINS",
        "QWEN_MAX_QUEUE",
        "QWEN_PARALLEL",
        "QWEN_THREADS",
        "QWEN_CONTEXT",
        "QWEN_VRAM_RESERVE_MIB",
        "QWEN_ALLOW_ANONYMOUS",
    }
    for key in list(os.environ):
        if key.startswith(("QWEN_", "STRATA_")) and key not in keep:
            del os.environ[key]
    if not LOCAL_ENGINE.is_file():
        raise RuntimeError("Missing deployed SM89 engine")
    if not available("q4", "df2") or not model_path("ple").is_file():
        raise RuntimeError(f"Incomplete {EDITION} package. Run `python local.py check --full`.")
    if not second_shard(model_path("q4")).samefile(model_path("q4-ple")):
        raise RuntimeError("Mismatched n-gram companion file")
    os.environ["QWEN_POLY_EXE"] = str(LOCAL_ENGINE)
    os.environ["QWEN_KV_INDEX_BF16"] = "1"


def production_files():
    yield BASE / "mmproj-BF16.gguf", FILES["vision"][2]
    if IS_WINDOWS:
        yield VISION_ENGINE, "7e32d7816b834981498c4a998d1794182295470f9d1ef404da76d17da0281d4b"
        yield TN / "cublas64_13.dll", "5add17ca3a604bc2ab87dae529bfeee92d03ff02d080356a8a063c8cda59d935"
        yield TN / "cublasLt64_13.dll", "b956f770feb0005a087a7c8f7becf0c2f51496997dc4bbc3080f4a4feee16a03"
    for key in ("q4", "q4-ple"):
        yield model_path(key), FILES[key.replace("q4", WEIGHT_SOURCE)][2]
    yield model_path("ple"), FILES["ple"][2]
    for key in ("df2", "df2-cfg"):
        yield BASE / "df2" / FILES[key][1], FILES[key][2]
    local = json.loads(Path(__file__).with_name("package.json").read_bytes())["files"]
    for path in (
        DEFAULT_PROFILE,
        POLY / "draft_vocab.bin",
        *(
            TOKENIZER_DIR / name
            for name in (
                "encoding_qwen4.py",
                "tokenization_qwen4.py",
                "tiktoken.model",
                "tokenizer_config.json",
            )
        ),
    ):
        yield path, local[path.name]
    info_name = "build-info.json" if IS_WINDOWS else "build-info-linux.json"
    info_path = BASE.parent / "native" / info_name
    sm120 = BASE.parent / ".rtx50" / "build-sm120.json"
    if IS_WINDOWS and sm120.is_file():
        info_path = sm120
    if info_path.is_file():
        yield LOCAL_ENGINE, json.loads(info_path.read_bytes())["installed_sha256"]


def verify_package(*, full=False):
    """Hash changed files before loading. Cache by filesystem identity and time."""
    stamp = BASE.parent / "runtime" / "verified.json"
    try:
        known = json.loads(stamp.read_bytes()) if not full else {}
    except (OSError, ValueError):
        known = {}
    if not isinstance(known, dict):
        known = {}

    def identity(path, digest):
        st = path.stat()
        return [digest, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]

    verified = {}
    if not second_shard(model_path("q4")).samefile(model_path("q4-ple")):
        raise RuntimeError("Unexpected Q4_K_M companion file")
    for path, digest in production_files():
        current = identity(path, digest)
        if current != known.get(path.name):
            with path.open("rb") as src:
                if hashlib.file_digest(src, "sha256").hexdigest() != digest:
                    raise RuntimeError("Unexpected SHA-256 for " + path.name)
            if current != identity(path, digest):
                raise RuntimeError("File changed during verification: " + path.name)
        verified[path.name] = current
    if verified != known:
        stamp.parent.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=stamp.parent, delete=False) as f:
            f.write(json.dumps(verified, indent=2).encode("utf-8"))
        Path(f.name).replace(stamp)


def executable():
    default = LOCAL_ENGINE if LOCAL_ENGINE.is_file() else POLY / f"strata-poly{EXE}"
    return Path(os.environ.get("QWEN_POLY_EXE", str(default)))


def model_path(key):
    if key in ("q4", "q4-ple"):
        if COMMUNITY:
            return BASE / HERETIC_DIR / FILES[key.replace("q4", WEIGHT_SOURCE)][1]
        return BASE / FILES[key][1]
    return BASE / Path(FILES[key][1]).name


def available(key, draft):
    paths = [executable(), DEFAULT_PROFILE, model_path(key), model_path("q4-ple" if key == "q4" else "ple")]
    if executable().name == f"strata-poly{EXE}" and IS_WINDOWS:
        paths.extend(TN / dll for dll in ("cublas64_13.dll", "cublasLt64_13.dll", "cudart64_13.dll"))
    if draft != "none":
        paths.append(POLY / "draft_vocab.bin")
    if draft == "df2":
        paths += [BASE / "df2" / name for name in ("model.safetensors", "config.json")]
    return all(p.is_file() for p in paths)


def second_shard(model):
    companion = model.with_name(model.name.replace("00001-of", "00002-of"))
    if model.parent.name in ("UD-Q4_K_M", HERETIC_DIR):
        if not companion.is_file():
            raise FileNotFoundError("Missing published n-gram shard 2")
        return companion
    if not companion.exists():
        try:
            os.link(model_path("ple"), companion)
        except FileExistsError:
            pass
    return companion


def env(context=262144, slots=1):
    variables = os.environ.copy()
    for secret in ("QWEN_LOCAL_KEY", "QWEN_LOCAL_ADMIN", "QWEN_API_KEY", "QWEN_API_KEYS"):
        variables.pop(secret, None)
    if IS_WINDOWS:
        cuda = Path(variables.get("CUDA_PATH_V12_8", variables.get("CUDA_PATH", ""))) / "bin"
        variables["PATH"] = os.pathsep.join([str(cuda), str(TN), variables.get("PATH", "")])
    # Compute dynamic RAM-safe cold-expert DDR5 mirror cap + context/slots-aware GPU-pinning cap.
    # On 32 GiB Windows WDDM hosts (shared GPU pinned RAM cap ~50% of RAM), reserve exact
    # worst-case Q8_0 host KV for (context, slots) plus ~3.0 GiB fixed UVA/DWM/staging overhead.
    try:
        import psutil

        vm = psutil.virtual_memory()
        total_gib = vm.total / (1024**3)
        avail_gib = vm.available / (1024**3)
        mirror_gib = max(6, min(14, int(max(avail_gib - 6.0, 14.0 if total_gib >= 30.0 else 6.0))))
        if os.name == "nt" and total_gib <= 36.0:
            n_seqs = (slots + 1) if slots > 1 else 1
            kv_dev_rows = 16384 if slots <= 1 else (8192 if slots <= 3 else 6144)
            host_kv_bytes = sum(
                max(0, context - min(context, (2 * kv_dev_rows) if s == 0 else kv_dev_rows)) * 10880
                for s in range(n_seqs)
            )
            host_kv_gib = host_kv_bytes / (1024**3)
            pin_gib = round(max(1.5, min(8.0, total_gib * 0.48 - 3.0 - host_kv_gib)), 1)
            variables.setdefault("STRATA_POLY_MIRROR_PIN_GIB", str(pin_gib))
    except Exception:
        mirror_gib = 14
        if os.name == "nt":
            variables.setdefault("STRATA_POLY_MIRROR_PIN_GIB", "3.0")
    variables.setdefault("STRATA_POLY_MIRROR_MAX_GIB", str(mirror_gib))
    variables.setdefault("STRATA_POLY_DF2_CB_UVA", "1")
    variables.setdefault("STRATA_POLY_OUTPUT_UVA", "1")
    variables.setdefault("STRATA_POLY_MOE_SKIP_NULL", "1")
    variables.setdefault("STRATA_POLY_SKIP_COUNT_PICKS", "1")
    variables.setdefault("STRATA_POLY_PROFILE_RO", "1")
    variables.setdefault("STRATA_POLY_HYBRID_COLD_PCT", "0")
    variables.setdefault("STRATA_POLY_TARGET_SCREEN", "1")
    variables.setdefault("STRATA_POLY_DF2_SCREEN_VOCAB", "98304")
    variables.setdefault("STRATA_POLY_DF2_GEMM_TC", "1")
    variables.setdefault("STRATA_POLY_OMNI_TREE", "0")
    variables.setdefault("STRATA_POLY_LOOKUP_AIMD", "0")
    variables.setdefault("STRATA_POLY_STACK_LIMIT", "256")
    variables.setdefault("STRATA_PLE_CACHE_FILE", str(DEFAULT_PLE_CACHE))
    variables.setdefault("STRATA_PLE_CACHE_ROWS", "8388608")
    variables.setdefault("STRATA_QWEN4_PLE_AHEAD", "0")
    variables.setdefault("STRATA_DCUT", "0")
    variables.setdefault("STRATA_POLY_HYBRID_MEGA", "0")
    variables.setdefault("STRATA_POLY_GR_FUSED", "1")
    variables.setdefault("STRATA_POLY_PASS_GRAPHS", "16")
    variables.setdefault("STRATA_POLY_WIDE_MMA", "1")
    variables.setdefault("STRATA_POLY_STOCHASTIC_MTP", "1")
    variables.setdefault("QWEN_KV_DEVICE_ROWS", "16384")
    variables.setdefault("QWEN_KV_INDEX_BF16", "1")
    variables.setdefault("QWEN_QSA_STAGE_MIB", "64")
    variables.setdefault("STRATA_POLY_READ_MIB", "256")
    variables.setdefault("STRATA_QSA_V3", "1")
    variables.setdefault("STRATA_POLY_PREFILL_FAST", "1")
    variables.setdefault("STRATA_POLY_HC_UP_FUSED", "1")
    # Hyper-Connection rows stay native Q8_0 (FP8 E4M3: +2.6% row error, Q6_K: +2.0%).
    variables.setdefault("STRATA_POLY_HC_NATIVE", "1")
    return variables


def vram_reserve_mib(context, multi_batch):
    """VRAM margin left outside the engine's pool.

    Windows (WDDM) needs 384-512 MiB for DWM/DXGI. On a headless Linux host nothing else
    owns the GPU, so the margin shrinks to CUDA-context slack and the freed VRAM goes to
    hot experts. QWEN_VRAM_RESERVE_MIB overrides either default.
    """
    override = os.environ.get("QWEN_VRAM_RESERVE_MIB", "").strip()
    if override.isdigit() and int(override) >= 64:
        return override
    if not IS_WINDOWS:
        return "192"
    return ("384" if context <= 262144 else "512") if multi_batch else ("448" if context <= 262144 else "512")


def poly_command(key, draft, context, threads, profile, greedy, ple=None, *, slots=0):
    if ple is None:
        ple = SERVING_PLE if key == "q4" else "q8"
    if key == "q4" and ple not in (PACKAGE_PLE, SERVING_PLE):
        raise ValueError(f"{QUANTIZATION} must use its original second shard")
    if key != "q4" and ple == PACKAGE_PLE:
        raise ValueError("This PLE belongs to UD-Q4_K_M")
    model = model_path(key)
    second_shard(model)
    large = context > 524288
    kv = "q8_0" if slots else kv_format(context, key)
    engine = str(executable())
    prefix_dir = BASE.parent / "runtime" / "prefix-cache"
    conv_dir = BASE.parent / "runtime" / "conv-cache"
    prefix_dir.mkdir(parents=True, exist_ok=True)
    conv_dir.mkdir(parents=True, exist_ok=True)
    multi_batch = slots > 1
    cmd = [
        engine,
        "--model",
        str(model),
        "--serve",
        "--max-context",
        str(context),
        "--kv",
        kv,
        "--vram-pool",
        "--vram-reserve-mib",
        vram_reserve_mib(context, multi_batch),
        "--dense-requant",
        "q6_k",
        "--snap-dtype",
        "bf16",
        "--expert-profile",
        str(profile),
        "--threads",
        str(threads),
        "--eos-ids",
        "248044,248046",
        "--ple-direct" if large or key == "q4" or ple in ("bf16", PACKAGE_PLE) else "--ple-mmap",
        "--expert-swaps",
        "0",
        "--window",
        "6",
        "--prompt-batch",
        "1536" if multi_batch else "2048",
        "--stage-ahead",
        "512",
        "--stage-ring",
        "1",
        "--stage-next",
        "0",
        "--tail-skip",
        "0",
        "--defer-rank",
        "off",
        "--radix-prefix",
        "--radix-fork-min",
        "64",
        "--checkpoint-dtype",
        "q8_0",
        "--shared-prefix-mib",
        "512",
        "--conversation-cache-mib",
        "1024",
        "--conversation-cache-slots",
        str(max(8, slots * 2)),
        "--conversation-cache-min-tokens",
        "256",
        "--conversation-cache-min-free-mib",
        "2048",
        "--conversation-cache-disk-dir",
        str(conv_dir),
        "--conversation-cache-disk-mib",
        "24576",
        "--conversation-cache-disk-min-tokens",
        "512",
    ]
    if not multi_batch and context >= 65536:
        # Bit-exact Q8_0 4K VRAM ring + 4096x4-cell VRAM LRU block cache (keeps CUDA graphs + DFlash2 active).
        cmd += ["--kv-block-cache", "4096", "--kv-block-stage-above", "0"]
    if multi_batch:
        cmd += [
            "--batch",
            str(slots),
            "--batch-mtp",
            "on",
            "--prompt-cache",
            "4",
            "--prompt-cache-every",
            "0",
            "--trace-events",
        ]
    if ple == "bf16":
        cmd += ["--ple-gguf", str(model_path("ple-bf16"))]
    elif key == "q4" and ple == SERVING_PLE:
        cmd += ["--ple-gguf", str(model_path("ple"))]
    if draft == "none":
        cmd.append("--no-draft")
    else:
        if draft == "df2":
            cmd += ["--dflash2", str(BASE / "df2"), "--draft-screen"]
        else:
            cmd += ["--draft-vocab-file", str(POLY / "draft_vocab.bin"), "--draft-head-q4"]
        if not greedy:
            cmd += ["--leviathan", "--draw-temp", "0.7"]
    return cmd


@contextlib.contextmanager
def native_log(verbose):
    if verbose:
        yield None
        return
    with tempfile.TemporaryFile() as log:
        try:
            yield log
        except Exception:
            log.seek(max(0, log.tell() - 4096))
            print(log.read().decode(errors="replace"), file=sys.stderr)
            raise


@contextlib.contextmanager
def child_process(cmd, stderr, *, environment=None, **kwargs):
    proc = subprocess.Popen(
        cmd,
        env=environment if environment is not None else env(),
        stdin=subprocess.PIPE,
        stderr=stderr,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        **kwargs,
    )
    try:
        yield proc
    finally:
        if proc.poll() is None:
            try:
                if "--serve" in cmd:
                    proc.stdin.write(b"QUIT\n")
                    proc.stdin.flush()
                else:
                    proc.terminate()
                proc.stdin.close()
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                proc.terminate()
                proc.wait()
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                with contextlib.suppress(OSError):
                    pipe.close()


class Decode:
    def __init__(self, tok, effort, stream=True):
        import codecs

        self.tok = tok
        self.stream = stream
        self.ids = []
        self.times = []
        self.effort = effort
        self.answer = 0 if effort == "off" else None
        self.decoder = codecs.getincrementaldecoder("utf8")(errors="replace")

    def token(self, token):
        if token in (248044, 248046):
            return
        self.ids.append(token)
        self.times.append(perf_counter())
        if token == 248069 and self.answer is None:
            self.answer = len(self.ids)
        elif not self.stream:
            return
        elif self.answer is not None:
            print(self.decoder.decode(self.tok.model.decode_single_token_bytes(token)), end="", flush=True)

    def rate(self, first, end):
        if end - first <= 1:
            return None
        duration = self.times[end - 1] - self.times[first]
        return (end - first - 1) / duration if duration else None

    def result(self, begin):
        if not self.ids:
            raise RuntimeError("Engine returned no generated tokens")
        if self.stream:
            print(self.decoder.decode(b"", final=True))
        n = len(self.ids)
        start = n if self.answer is None else self.answer
        thoughts = max(0, start - int(self.answer is not None and self.answer > 0))
        return {
            "generated_tokens": n,
            "decode_steps": n - 1,
            "ttft_seconds": self.times[0] - begin,
            "decode_seconds": self.times[-1] - self.times[0],
            "decode_tps": self.rate(0, n),
            "thinking_tokens": thoughts,
            "thinking_tps": self.rate(0, thoughts),
            "answer_tokens": n - start,
            "answer_tps": self.rate(start, n),
            "first_answer_seconds": self.times[start] - begin if start < n else None,
            "answer": self.tok.model.decode(self.ids[start:]),
            "text": self.tok.model.decode(self.ids),
            "ids": self.ids,
        }


def sample_args(args):
    thinking = args.effort != "off"
    return {
        "temperature": 0.0 if args.greedy else (1.0 if thinking else 0.7),
        "top_p": 0.95 if thinking else 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "seed": args.seed,
        "penalty_present": 0.0 if thinking else 1.5,
        **getattr(args, "sampling", {}),
    }


@contextlib.contextmanager
def poly_session(args, context, folder, extra=()):
    profile = Path(folder) / "expert.prof"
    shutil.copyfile(DEFAULT_PROFILE, profile)
    slots = getattr(args, "slots", 0)
    cmd = poly_command(
        args.backend, args.draft, context, args.threads, profile, args.greedy, args.ple, slots=slots
    ) + list(extra)
    load = perf_counter()
    if getattr(args, "production", False) and (
        args.backend != "q4"
        or args.ple != SERVING_PLE
        or cmd.count("--ple-gguf") != 1
        or cmd[cmd.index("--ple-gguf") + 1] != str(model_path("ple"))
        or "--hc-fp8" in cmd
        or executable() != LOCAL_ENGINE
        or any(k.startswith("QWEN_OVERLAY_") or k == "QWEN_BF16_TOKENS" for k in os.environ)
        or cmd.count("--model") != 1
        or cmd[cmd.index("--model") + 1] != str(model_path("q4"))
    ):
        raise RuntimeError("Production inference requires the pinned model for the active edition")
    variables = None
    if getattr(args, "production", False):
        verify_package()
        variables = env(context=context, slots=slots or 1)
    if args.ple in PLE_CACHE:
        # A row cache holds rows of one table format only.
        variables = variables if variables is not None else env(context=context, slots=slots or 1)
        variables["STRATA_PLE_CACHE_FILE"] = str(PLE_CACHE[args.ple])
    if getattr(args, "production", False):
        if slots > 1:
            variables.update(
                STRATA_POLY_HYBRID_DF2="1",
                STRATA_POLY_MULTI_SEG_ATTN="1",
                QWEN_KV_DEVICE_ROWS=str(8192 if slots <= 3 else 6144),
                QWEN_MIXED_PREFILL_ROWS="8192",
                QWEN_SLOT_CHECKPOINTS="1",
                QWEN_COOPERATIVE_PREFILL="1",
            )
        for flag in (
            "--model",
            "--draft-vocab-file",
            "--draft-model",
            "--dflash2",
            "--expert-profile",
            "--shared-prefix-dir",
            "--conversation-cache-disk-dir",
            "--ple-gguf",
        ):
            if flag in cmd:
                i = cmd.index(flag) + 1
                cmd[i] = str(Path(cmd[i]).relative_to(BASE.parent))
    with (
        native_log(args.result) as log,
        child_process(cmd, log, stdout=subprocess.PIPE, environment=variables, cwd=BASE.parent) as proc,
    ):
        info = {}
        for line in proc.stdout:
            if line.startswith(b"INFO "):
                info = dict(f.split("=", 1) for f in line.decode().split()[1:] if "=" in f)
            if line.startswith(b"READY "):
                expected_batch = slots if slots > 1 else 0
                if slots and (int(info.get("batch_slots", 0)) != expected_batch or int(line.split()[1]) != context):
                    raise RuntimeError("Native batch configuration mismatch")
                proc.engine_info = info
                yield proc, perf_counter() - load
                break
            if line.startswith(b"ERR "):
                raise RuntimeError(line.decode(errors="replace"))
        else:
            raise RuntimeError(f"PolyStrata failed to load ({proc.wait()})")
