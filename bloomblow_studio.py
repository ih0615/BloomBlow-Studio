"""Local web GUI backend for BloomBlow two-stage ComfyUI workflows (Illust -> Motion + Single-frame re-roll)."""

import argparse
import atexit
import ctypes
import ctypes.wintypes as w
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_illust_frames as gi
import generate_motion_frames as gmf
import generate_union_motion as gum

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "studio_config.json")
_STARTUP_CFG: dict = {}
if os.path.isfile(CONFIG_PATH):
    try:
        with open(CONFIG_PATH, encoding="utf-8") as _cf:
            _loaded_cfg = json.load(_cf)
            if isinstance(_loaded_cfg, dict):
                _STARTUP_CFG = _loaded_cfg
    except Exception:
        _STARTUP_CFG = {}

if not os.environ.get("BLOOMBLOW_COMFY_DIR"):
    _saved_dir = str(_STARTUP_CFG.get("comfy_dir") or "").strip()
    if _saved_dir and os.path.isdir(_saved_dir):
        gmf.COMFY_ROOT = os.path.abspath(_saved_dir)
        gmf.COMFY_INPUT = os.environ.get("BLOOMBLOW_COMFY_INPUT", os.path.join(gmf.COMFY_ROOT, "input"))
        gmf.COMFY_OUTPUT = os.environ.get("BLOOMBLOW_COMFY_OUTPUT", os.path.join(gmf.COMFY_ROOT, "output"))

COMFY_CUSTOM_NODES = [
    ("comfyui-ipadapter", "https://github.com/comfyorg/comfyui-ipadapter.git",
     "https://github.com/comfyorg/comfyui-ipadapter/archive/refs/heads/main.zip", False),
    ("comfyui_controlnet_aux", "https://github.com/Fannovel16/comfyui_controlnet_aux.git",
     "https://github.com/Fannovel16/comfyui_controlnet_aux/archive/refs/heads/main.zip", True),
]

COMFY_MODELS = [
    # WAI-illustrious-SDXL v170 (default engine + Union Pose/Depth + NOOB-IPA)
    ("waiIllustriousSDXL_v170", "LyliaEngine/waiIllustriousSDXL_v170", "waiIllustriousSDXL_v170.safetensors",
     os.path.join("models", "checkpoints", "waiIllustriousSDXL_v170.safetensors"),
     "f116b0c78ff441467b0cdc8f1936e1ed18ea31e9997c7b132b1b8db533f0bd04"),
    ("xinsir-controlnet-union-sdxl-1.0", "xinsir/controlnet-union-sdxl-1.0", "diffusion_pytorch_model.safetensors",
     os.path.join("models", "controlnet", "xinsir-controlnet-union-sdxl-1.0.safetensors"),
     "a9e13fd61f3193887791c8a0dd07a07202174dc47d5ddaea94ea1344f07c7467"),
    ("CLIP-ViT-H-14", "h94/IP-Adapter", "models/image_encoder/model.safetensors",
     os.path.join("models", "clip_vision", "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"),
     "6ca9667da1ca9e0b0f75e46bb030f7e011f44f86cbfb8d5a36590fcd7507b030"),
    ("ip_adapter_Noobtest_800000", "kataragi/Noob_ipadapter", "ip_adapter_Noobtest_800000.bin",
     os.path.join("models", "ipadapter", "ip_adapter_Noobtest_800000.bin"),
     "8bdbc67d432c73e93649d9f87e99753064410a09513692cf77d957de9e0aeef7"),
    # Shared Canny ControlNet (the-seed inpaint mode)
    ("controlnet-canny-sdxl-1.0", "xinsir/controlnet-canny-sdxl-1.0", "diffusion_pytorch_model.safetensors",
     os.path.join("models", "controlnet", "controlnet-canny-sdxl-1.0.safetensors"),
     "bf47cd757ceaf2572c53321329ef819ea38c09a6e3783588387913cd94dff47c"),
    # Animagine XL 3.1 (legacy backup engine)
    ("animagine-xl-3.1", "cagliostrolab/animagine-xl-3.1", "animagine-xl-3.1.safetensors",
     os.path.join("models", "checkpoints", "animagine-xl-3.1.safetensors"),
     "e3c47aedb06418c6c331443cd89f2b3b3b34b7ed2102a3d4c4408a8d35aad6b0"),
    ("ip-adapter-plus_sdxl_vit-h", "h94/IP-Adapter", "sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors",
     os.path.join("models", "ipadapter", "ip-adapter-plus_sdxl_vit-h.safetensors"),
     "3f5062b8400c94b7159665b21ba5c62acdcd7682262743d7f2aefedef00e6581"),
]

COMFY_DIR = gmf.COMFY_ROOT
COMFY_BASE = os.path.dirname(COMFY_DIR)
COMFY_PY = gmf._first_existing(
    "BLOOMBLOW_COMFY_PY",
    os.path.join(COMFY_BASE, ".venv", "Scripts", "python.exe"),
    os.path.join(COMFY_BASE, "python_embeded", "python.exe"),
    os.path.join(HERE, ".venv", "Scripts", "python.exe"),
    sys.executable,
)
_SAVED_PROJECT_DIR = str(_STARTUP_CFG.get("project_dir") or "").strip()
DEFAULT_PROJECT_DIR = (
    os.environ.get("BLOOMBLOW_PROJECT_DIR", "").strip()
    or (_SAVED_PROJECT_DIR if _SAVED_PROJECT_DIR else "")
    or (
        os.path.join(gmf.COMFY_OUTPUT, "BloomBlowFullCycleTest")
        if os.path.isdir(os.path.join(gmf.COMFY_OUTPUT, "BloomBlowFullCycleTest"))
        else os.path.join(gmf.COMFY_OUTPUT, "BloomBlowStudio")
    )
)
ALLOWED_ROOTS = tuple(
    os.path.realpath(p) for p in {
        HERE,
        COMFY_BASE,
        COMFY_DIR,
        gmf.COMFY_OUTPUT,
        gmf.SEED_ROOT,
        DEFAULT_PROJECT_DIR,
        os.path.dirname(DEFAULT_PROJECT_DIR),
        *(p.strip() for p in os.environ.get("BLOOMBLOW_ALLOWED_ROOTS", "").split(";") if p.strip()),
    } if p
)

_LOCK = threading.Lock()
_CANCEL = threading.Event()
_COMFY_PROC: subprocess.Popen | None = None
_COMFY_JOB_HANDLE: int | None = None
_JOB: dict = {
    "running": False,
    "kind": "",
    "progress": 0,
    "total": 0,
    "current_frame": "",
    "message": "대기 중",
    "error": "",
    "last_output": "",
    "last_bbpack": "",
    "completed_seq": 0,
    "started_at": 0.0,
    "logs": [],
}
_QUEUE: list[tuple[str, dict, str]] = []


def _log(msg: str):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    with _LOCK:
        _JOB["message"] = msg
        _JOB["logs"] = (_JOB["logs"] + [line])[-80:]


_COMFY_PROBE_LOCK = threading.Lock()
_COMFY_PROBE_CACHE = {"ts": 0.0, "ok": False, "fails": 0}
_DEPS_CACHE_LOCK = threading.Lock()
_DEPS_CACHE = {"ts": 0.0, "dir": "", "missing": [], "styles": []}
_BROWSE_LOCK = threading.Lock()


def _pick_dir_native(initial_dir: str = "", title: str = "폴더 선택") -> str:
    """Open the native Windows Explorer folder picker (IFileOpenDialog) directly via Win32 COM."""
    ole32 = ctypes.windll.ole32
    shell32 = ctypes.windll.shell32
    u32 = ctypes.windll.user32

    class _GUID(ctypes.Structure):
        _fields_ = [("Data1", w.DWORD), ("Data2", w.WORD), ("Data3", w.WORD), ("Data4", ctypes.c_ubyte * 8)]

        def __init__(self, s: str):
            u = uuid.UUID(s)
            super().__init__(u.time_low, u.time_mid, u.time_hi_version, (ctypes.c_ubyte * 8)(*u.bytes[8:]))

    clsid_dlg = _GUID("{DC1C5A9C-E88A-4dde-A5A1-60F82A20AEF7}")
    iid_dlg = _GUID("{d57c7288-d4ad-4768-be02-9d969532d960}")
    iid_item = _GUID("{43826d1e-e718-42ee-bc55-a1e261c37bfe}")

    shell32.SHCreateItemFromParsingName.argtypes = [w.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
    shell32.SHCreateItemFromParsingName.restype = ctypes.c_long
    ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]

    # Bring the dialog in front of the browser once it opens
    def _nudge_front():
        cur_pid = os.getpid()
        found_hw = []
        cb_t = ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)

        def _cb(hwnd, _lp):
            pid = w.DWORD()
            u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if pid.value == cur_pid and u32.IsWindowVisible(hwnd):
                found_hw.append(hwnd)
            return True

        cb = cb_t(_cb)
        for _ in range(30):
            found_hw.clear()
            u32.EnumWindows(cb, 0)
            if found_hw:
                hw = found_hw[-1]
                u32.SetWindowPos(hw, w.HWND(-1), 0, 0, 0, 0, 0x0003)  # HWND_TOPMOST | SWP_NOSIZE | SWP_NOMOVE
                u32.SetForegroundWindow(hw)
                u32.SetWindowPos(hw, w.HWND(-2), 0, 0, 0, 0, 0x0003)  # HWND_NOTOPMOST
                break
            time.sleep(0.05)

    threading.Thread(target=_nudge_front, daemon=True).start()

    ole32.CoInitializeEx(None, 2)  # COINIT_APARTMENTTHREADED
    dlg = ctypes.c_void_p()
    try:
        hr = ole32.CoCreateInstance(ctypes.byref(clsid_dlg), None, 1, ctypes.byref(iid_dlg), ctypes.byref(dlg))
        if hr != 0 or not dlg:
            return ""
        vt = ctypes.cast(ctypes.cast(dlg, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        release_fn = ctypes.WINFUNCTYPE(w.ULONG, ctypes.c_void_p)(vt[2])
        show_fn = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, w.HWND)(vt[3])
        set_opts = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, w.DWORD)(vt[9])
        get_opts = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(w.DWORD))(vt[10])
        set_folder = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(vt[12])
        set_title = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, w.LPCWSTR)(vt[17])
        get_result = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))(vt[20])

        opts = w.DWORD()
        get_opts(dlg, ctypes.byref(opts))
        set_opts(dlg, opts.value | 0x20 | 0x40 | 0x800)  # FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST
        if title:
            set_title(dlg, title)
        if initial_dir and os.path.isdir(initial_dir):
            init_item = ctypes.c_void_p()
            if shell32.SHCreateItemFromParsingName(initial_dir, None, ctypes.byref(iid_item), ctypes.byref(init_item)) == 0 and init_item:
                set_folder(dlg, init_item)
                ivt = ctypes.cast(ctypes.cast(init_item, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
                ctypes.WINFUNCTYPE(w.ULONG, ctypes.c_void_p)(ivt[2])(init_item)

        if show_fn(dlg, None) != 0:
            return ""
        res_item = ctypes.c_void_p()
        if get_result(dlg, ctypes.byref(res_item)) != 0 or not res_item:
            return ""
        rvt = ctypes.cast(ctypes.cast(res_item, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        get_name = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, w.DWORD, ctypes.POINTER(w.LPWSTR))(rvt[5])
        r_rel = ctypes.WINFUNCTYPE(w.ULONG, ctypes.c_void_p)(rvt[2])
        psz = w.LPWSTR()
        out = ""
        if get_name(res_item, 0x80058000, ctypes.byref(psz)) == 0 and psz:  # SIGDN_FILESYSPATH
            out = psz.value or ""
            ole32.CoTaskMemFree(psz)
        r_rel(res_item)
        return out
    finally:
        if dlg:
            vt = ctypes.cast(ctypes.cast(dlg, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
            ctypes.WINFUNCTYPE(w.ULONG, ctypes.c_void_p)(vt[2])(dlg)
        ole32.CoUninitialize()


def _browse_local_folder(initial_dir: str = "", title: str = "폴더 선택") -> str:
    """Open a native folder picker on Windows loopback hosts without requiring tkinter or PowerShell."""
    if os.name != "nt":
        raise RuntimeError("폴더 탐색기는 Windows 로컬 환경에서만 지원됩니다.")
    init = os.path.abspath(initial_dir.strip()) if (initial_dir or "").strip() else ""
    while init and not os.path.isdir(init):
        parent = os.path.dirname(init)
        if parent == init:
            init = ""
            break
        init = parent
    si = subprocess.STARTUPINFO()
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    si.wShowWindow = 1  # SW_SHOWNORMAL so Explorer dialog is never hidden by parent's SW_HIDE
    with _BROWSE_LOCK:
        try:
            ctypes.windll.user32.AllowSetForegroundWindow(-1)
        except Exception:
            pass
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--pick-dir", init, title or "폴더 선택"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            startupinfo=si,
            timeout=180,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"폴더 탐색기 실행 실패: {err[-300:]}")
    return proc.stdout.decode("utf-8", errors="replace").strip()


def _invalidate_status_caches():
    with _COMFY_PROBE_LOCK:
        _COMFY_PROBE_CACHE["ts"] = 0.0
    with _DEPS_CACHE_LOCK:
        _DEPS_CACHE["ts"] = 0.0


def _comfy_alive(force: bool = False) -> bool:
    """Probe ComfyUI /system_stats with short caching so 600ms UI polling never floods :8188 sockets."""
    proc = _COMFY_PROC
    if proc is not None and proc.poll() is not None:
        with _COMFY_PROBE_LOCK:
            _COMFY_PROBE_CACHE.update({"ts": time.monotonic(), "ok": False, "fails": 0})
        return False

    with _LOCK:
        job_running = bool(_JOB["running"])
    ttl = 3.0 if job_running else 2.0

    with _COMFY_PROBE_LOCK:
        now = time.monotonic()
        if not force and (now - _COMFY_PROBE_CACHE["ts"]) < ttl:
            return bool(_COMFY_PROBE_CACHE["ok"])

        parsed = urllib.parse.urlparse(gmf.COMFY_URL)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8188
        ok = False
        conn = None
        try:
            conn = http.client.HTTPConnection(host, port, timeout=2.0)
            conn.request("GET", "/system_stats", headers={"Connection": "close"})
            resp = conn.getresponse()
            resp.read()
            ok = resp.status == 200
        except Exception:
            ok = False
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

        _COMFY_PROBE_CACHE["ts"] = time.monotonic()
        if ok:
            _COMFY_PROBE_CACHE["ok"] = True
            _COMFY_PROBE_CACHE["fails"] = 0
        else:
            _COMFY_PROBE_CACHE["fails"] += 1
            # Tolerate a single brief timeout while ComfyUI is alive and busy loading/sampling
            proc_alive = proc is not None and proc.poll() is None
            if not (_COMFY_PROBE_CACHE["ok"] and (job_running or proc_alive) and _COMFY_PROBE_CACHE["fails"] < 2):
                _COMFY_PROBE_CACHE["ok"] = False
        return bool(_COMFY_PROBE_CACHE["ok"])


COMFY_VRAM_PRESETS: dict[str, list[str]] = {
    "balanced": ["--disable-dynamic-vram", "--disable-async-offload", "--disable-pinned-memory", "--reserve-vram", "1.0"],
    "lowvram": ["--lowvram", "--disable-dynamic-vram", "--disable-async-offload", "--reserve-vram", "1.5"],
    "default": [],
}


def _read_studio_config() -> dict:
    if os.path.isfile(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, encoding="utf-8") as cf:
                loaded = json.load(cf)
                if isinstance(loaded, dict):
                    return loaded
        except Exception:
            pass
    return {}


def _write_studio_config(updates: dict):
    cfg = _read_studio_config()
    cfg.update(updates)
    with open(CONFIG_PATH, "w", encoding="utf-8") as cf:
        json.dump(cfg, cf, ensure_ascii=False, indent=2)


def _get_comfy_vram_config() -> tuple[str, list[str]]:
    cfg = _read_studio_config()
    raw_args = cfg.get("comfy_args")
    args_list = (
        [str(x) for x in raw_args if str(x).strip()]
        if isinstance(raw_args, list)
        else (shlex.split(raw_args.strip(), posix=False) if isinstance(raw_args, str) and raw_args.strip() else [])
    )
    mode = str(cfg.get("comfy_mode") or "").strip()
    if mode not in (*COMFY_VRAM_PRESETS.keys(), "custom"):
        mode = next((k for k, v in COMFY_VRAM_PRESETS.items() if v == args_list), "custom" if args_list else "default")
    if mode in COMFY_VRAM_PRESETS:
        return mode, list(COMFY_VRAM_PRESETS[mode])
    return "custom", args_list


def _extra_comfy_args() -> list[str]:
    """Read optional user ComfyUI CLI flags from BLOOMBLOW_COMFY_ARGS or studio_config.json."""
    env_args = os.environ.get("BLOOMBLOW_COMFY_ARGS", "").strip()
    if env_args:
        return shlex.split(env_args, posix=False)
    _, args_list = _get_comfy_vram_config()
    return args_list


def _apply_comfy_config(mode: str, custom_args: str | list[str] = "") -> tuple[str, list[str]]:
    m = (mode or "balanced").strip()
    if m in COMFY_VRAM_PRESETS:
        args_list = list(COMFY_VRAM_PRESETS[m])
    else:
        m = "custom"
        args_list = (
            [str(x) for x in custom_args if str(x).strip()]
            if isinstance(custom_args, list)
            else shlex.split(str(custom_args or "").strip(), posix=False)
        )
    _write_studio_config({"comfy_mode": m, "comfy_args": args_list})
    _invalidate_status_caches()
    return m, args_list


def _apply_comfy_dir(raw_dir: str) -> str:
    global COMFY_DIR, COMFY_BASE, COMFY_PY, ALLOWED_ROOTS
    p = os.path.abspath((raw_dir or "").strip())
    if not os.path.isfile(os.path.join(p, "main.py")) and os.path.isfile(os.path.join(p, "ComfyUI", "main.py")):
        p = os.path.join(p, "ComfyUI")
    assert os.path.isfile(os.path.join(p, "main.py")), f"ComfyUI 폴더(main.py 포함)를 찾을 수 없습니다: {p}"
    COMFY_DIR = p
    COMFY_BASE = os.path.dirname(p)
    COMFY_PY = gmf._first_existing(
        "BLOOMBLOW_COMFY_PY",
        os.path.join(COMFY_BASE, ".venv", "Scripts", "python.exe"),
        os.path.join(COMFY_BASE, "python_embeded", "python.exe"),
        os.path.join(HERE, ".venv", "Scripts", "python.exe"),
        sys.executable,
    )
    gmf.COMFY_ROOT = p
    gmf.COMFY_INPUT = os.path.join(p, "input")
    gmf.COMFY_OUTPUT = os.path.join(p, "output")
    ALLOWED_ROOTS = tuple(dict.fromkeys([
        *ALLOWED_ROOTS,
        os.path.realpath(COMFY_BASE),
        os.path.realpath(COMFY_DIR),
        os.path.realpath(gmf.COMFY_OUTPUT),
    ]))
    _write_studio_config({"comfy_dir": p})
    _invalidate_status_caches()
    return p


def _get_cached_status_meta() -> tuple[list[str], list[str]]:
    cd = COMFY_DIR
    now = time.monotonic()
    with _DEPS_CACHE_LOCK:
        if _DEPS_CACHE["dir"] == cd and (now - _DEPS_CACHE["ts"]) < 5.0 and _DEPS_CACHE["styles"]:
            return list(_DEPS_CACHE["styles"]), list(_DEPS_CACHE["missing"])
    styles = sorted(
        d for d in os.listdir(gmf.SEED_ROOT)
        if not d.startswith("_") and os.path.isdir(os.path.join(gmf.SEED_ROOT, d))
    )
    missing = _check_comfy_deps(cd)
    with _DEPS_CACHE_LOCK:
        _DEPS_CACHE.update({"ts": time.monotonic(), "dir": cd, "missing": missing, "styles": styles})
    return styles, missing


def _scan_hair_parts() -> dict:
    hp_root = os.path.join(gmf.SEED_ROOT, "_hair_parts")
    back, bangs, sub = [], [], []
    if os.path.isdir(hp_root):
        for d in sorted(os.listdir(hp_root)):
            if not os.path.isfile(os.path.join(hp_root, d, f"hair-{d}-idle-1.png")):
                continue
            if d == "slickback_base" or d.startswith("back_"):
                back.append(d)
            elif d.startswith("bangs_"):
                bangs.append(d)
            elif d.startswith("sub_"):
                sub.append(d)
    bald_base = os.path.isfile(os.path.join(gmf.SEED_ROOT, "_bald_base", "bald-idle-1.png"))
    return {"bald_base": bald_base, "back": back, "bangs": bangs, "sub": sub}


def _validate_hair_tokens(val: str, allow_sub: bool = False) -> str:
    raw = (val or "").strip()
    if not raw:
        return ""
    hp_root = os.path.join(gmf.SEED_ROOT, "_hair_parts")
    clean = []
    for tok in (t.strip() for t in raw.split(",")):
        if not tok:
            continue
        if not re.fullmatch(r"[A-Za-z0-9_-]+", tok):
            raise ValueError(f"허용되지 않은 헤어 파츠 이름: {tok}")
        if not os.path.isdir(os.path.join(hp_root, tok)):
            raise ValueError(f"존재하지 않는 헤어 파츠: {tok}")
        clean.append(tok)
    return ",".join(clean)


def _check_comfy_deps(comfy_dir: str = "") -> list[str]:
    cd = comfy_dir or COMFY_DIR
    if not os.path.isfile(os.path.join(cd, "main.py")):
        return ["ComfyUI/main.py"]
    missing = []
    for node_name, _, _, _ in COMFY_CUSTOM_NODES:
        if not os.path.isfile(os.path.join(cd, "custom_nodes", node_name, "__init__.py")):
            missing.append(f"node:{node_name}")
    for name, _, _, rel_path, _ in COMFY_MODELS:
        if not os.path.isfile(os.path.join(cd, rel_path)):
            missing.append(name)
    if os.path.isdir(gmf.PROGRAM_LORA_DIR):
        for fn in sorted(os.listdir(gmf.PROGRAM_LORA_DIR)):
            if fn.lower().endswith(".safetensors"):
                if not os.path.isfile(os.path.join(cd, "models", "loras", "bloomblow", fn)):
                    missing.append(f"lora:{fn}")
    if not (gmf.find_rembg_model(cd, "birefnet-toonout.onnx") or gmf.find_rembg_model(cd, "BiRefNet_lite.onnx")):
        missing.append("rembg:BiRefNet-ToonOut")
    if not gmf.find_rembg_model(cd, "isnet-anime.onnx"):
        missing.append("rembg:isnet-anime")
    return missing


def _download_resumable(url: str, dst: str, label: str, expected_sha256: str = "") -> bool:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    part = dst + ".part"
    size = os.path.getsize(part) if os.path.isfile(part) else 0
    headers = {"Accept-Encoding": "identity", "User-Agent": "BloomBlowStudio/1.0"}
    if size > 0:
        headers["Range"] = f"bytes={size}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        mode = "ab" if resp.status == 206 else "wb"
        if mode == "wb":
            size = 0
        total_bytes = 0
        cl = resp.headers.get("Content-Length")
        if cl and cl.isdigit():
            total_bytes = size + int(cl)
        last = time.monotonic()
        with open(part, mode) as f:
            while True:
                if _CANCEL.is_set():
                    return False
                chunk = resp.read(2 * 1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                size += len(chunk)
                if time.monotonic() - last >= 1.5:
                    f.flush()
                    pct_s = f" ({size * 100 // total_bytes}%)" if total_bytes > 0 else ""
                    _log(f"다운로드 중: {label} {size / (1024 ** 2):.0f} MB{pct_s}")
                    last = time.monotonic()
    if expected_sha256:
        _log(f"무결성(SHA256) 검증 중: {label}...")
        with open(part, "rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != expected_sha256:
            os.remove(part)
            raise ValueError(f"{label} 해시 불일치 (손상된 다운로드)")
    os.replace(part, dst)
    return True


def _install_node_requirements(node_dir: str, node_name: str):
    req_path = os.path.join(node_dir, "requirements.txt")
    if not os.path.isfile(req_path):
        return
    skip_pkgs = {"torch", "torchvision", "torchaudio", "onnxruntime-gpu", "importlib_metadata"}
    pkgs = []
    with open(req_path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            base = line.split(";", 1)[0].strip()
            pkg_name = re.split(r"[>=<!~\[\s]", base, maxsplit=1)[0].strip().lower()
            if pkg_name in skip_pkgs:
                continue
            pkgs.append(line)
    if not pkgs:
        return
    _log(f"  {node_name} 의존 패키지 설치 중 ({len(pkgs)}개)...")
    res = subprocess.run(
        [COMFY_PY, "-s", "-m", "pip", "install", "--disable-pip-version-check", *pkgs],
        capture_output=True, text=True,
    )
    if res.returncode != 0:
        tail = (res.stderr or res.stdout or "").strip().splitlines()[-3:]
        _log(f"  [경고] {node_name} 일부 패키지 설치 실패: {' | '.join(tail)}")


def _run_setup_job(params: dict):
    try:
        cd = params.get("comfy_dir") or COMFY_DIR
        cutout_models = [
            ("birefnet-toonout.onnx", gmf.ensure_birefnet_toonout_model),
            ("isnet-anime.onnx", gmf.ensure_isnet_anime_model),
        ]
        node_count = len(COMFY_CUSTOM_NODES)
        total = node_count + 1 + len(COMFY_MODELS) + len(cutout_models)
        with _LOCK:
            _JOB["total"] = total
            _JOB["progress"] = 0

        # 1..N Custom nodes
        for idx, (node_name, git_url, zip_url, install_reqs) in enumerate(COMFY_CUSTOM_NODES, 1):
            if _CANCEL.is_set():
                _log("자동 세팅 중지됨")
                return
            node_dir = os.path.join(cd, "custom_nodes", node_name)
            if os.path.isfile(os.path.join(node_dir, "__init__.py")):
                _log(f"[{idx}/{total}] 이미 있음: {node_name}")
            else:
                _log(f"[{idx}/{total}] {node_name} 커스텀 노드 설치 중...")
                os.makedirs(os.path.dirname(node_dir), exist_ok=True)
                git_bin = shutil.which("git")
                if git_bin:
                    subprocess.run([git_bin, "clone", "--depth", "1", git_url, node_dir], check=True)
                else:
                    zpath = os.path.join(cd, "custom_nodes", f"_{node_name}_tmp.zip")
                    if not _download_resumable(zip_url, zpath, node_name):
                        _log("자동 세팅 중지됨")
                        return
                    with zipfile.ZipFile(zpath, "r") as zf:
                        zf.extractall(os.path.dirname(node_dir))
                    os.remove(zpath)
                    extracted = os.path.join(os.path.dirname(node_dir), f"{node_name}-main")
                    if os.path.isdir(extracted) and not os.path.exists(node_dir):
                        os.replace(extracted, node_dir)
                if install_reqs:
                    _install_node_requirements(node_dir, node_name)
            with _LOCK:
                _JOB["progress"] = idx

        # LoRA sync
        if _CANCEL.is_set():
            _log("자동 세팅 중지됨")
            return
        lora_step = node_count + 1
        _log(f"[{lora_step}/{total}] BloomBlow 전용 LoRA 동기화 중...")
        gmf.sync_program_loras(cd)
        with _LOCK:
            _JOB["progress"] = lora_step

        # Public HF models
        for idx, (name, repo, rel_file, dst_rel, expected_sha) in enumerate(COMFY_MODELS, lora_step + 1):
            if _CANCEL.is_set():
                _log("자동 세팅 중지됨 (다음 실행 시 이어받기 가능)")
                return
            dst = os.path.join(cd, dst_rel)
            if os.path.isfile(dst):
                _log(f"[{idx}/{total}] 이미 있음: {name}")
                with _LOCK:
                    _JOB["progress"] = idx
                continue
            _log(f"[{idx}/{total}] {name} 메타데이터 확인 중...")
            try:
                rev = json.loads(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}", timeout=20).read().decode("utf-8"))["sha"]
            except Exception:
                rev = "main"
            url = f"https://huggingface.co/{repo}/resolve/{rev}/{rel_file}?download=true"
            ok = _download_resumable(url, dst, f"[{idx}/{total}] {name}", expected_sha)
            if not ok:
                _log("자동 세팅 중지됨 (다음 실행 시 이어받기 가능)")
                return
            with _LOCK:
                _JOB["progress"] = idx

        # CPU ONNX cutout models (expression + motion)
        for idx, (cname, ensure_fn) in enumerate(cutout_models, lora_step + 1 + len(COMFY_MODELS)):
            if _CANCEL.is_set():
                _log("자동 세팅 중지됨")
                return
            if gmf.find_rembg_model(cd, cname):
                _log(f"[{idx}/{total}] 이미 있음: {cname}")
            else:
                _log(f"[{idx}/{total}] 누끼 모델 다운로드 중: {cname}")
                ensure_fn(cd, log=_log, is_cancelled=_CANCEL.is_set)
            with _LOCK:
                _JOB["progress"] = idx

        _log(f"ComfyUI 자동 세팅 완료: {cd}")
    except Exception as exc:
        with _LOCK:
            _JOB["error"] = str(exc)
        _log(f"오류: {exc}")
    finally:
        _invalidate_status_caches()
        _finish_job()


def _attach_kill_on_close(proc: subprocess.Popen):
    """Bind spawned ComfyUI to a Win32 Job Object so killing Studio also terminates ComfyUI."""
    global _COMFY_JOB_HANDLE
    if os.name != "nt":
        return
    try:
        k32 = ctypes.windll.kernel32
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
        k32.CreateJobObjectW.restype = w.HANDLE
        k32.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
        k32.SetInformationJobObject.restype = w.BOOL
        k32.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
        k32.AssignProcessToJobObject.restype = w.BOOL
        k32.CloseHandle.argtypes = [w.HANDLE]

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
            )]

        class _BASIC_LIMIT(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", w.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", w.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", w.DWORD),
                ("SchedulingClass", w.DWORD),
            ]

        class _EXT_LIMIT(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BASIC_LIMIT),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        if _COMFY_JOB_HANDLE:
            k32.CloseHandle(_COMFY_JOB_HANDLE)
            _COMFY_JOB_HANDLE = None

        job = k32.CreateJobObjectW(None, None)
        if not job:
            return
        info = _EXT_LIMIT()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            k32.CloseHandle(job)
            return
        if not k32.AssignProcessToJobObject(job, int(proc._handle)):
            k32.CloseHandle(job)
            return
        _COMFY_JOB_HANDLE = job
    except Exception:
        pass


def _terminate_comfy():
    global _COMFY_JOB_HANDLE
    proc = _COMFY_PROC
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=4)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    if os.name == "nt" and _COMFY_JOB_HANDLE:
        try:
            ctypes.windll.kernel32.CloseHandle(_COMFY_JOB_HANDLE)
        except Exception:
            pass
        _COMFY_JOB_HANDLE = None


def _start_comfy() -> dict:
    global _COMFY_PROC
    if _comfy_alive(force=True):
        return {"ok": True, "already_running": True}
    if _COMFY_PROC is not None and _COMFY_PROC.poll() is None:
        return {"ok": True, "starting": True, "started_pid": _COMFY_PROC.pid}
    assert os.path.isfile(os.path.join(COMFY_DIR, "main.py")), f"ComfyUI를 찾을 수 없습니다: {COMFY_DIR}"
    gmf.sync_program_loras(COMFY_DIR)
    env = os.environ.copy()
    env.setdefault("HF_HOME", os.path.join(COMFY_BASE, "cache", "huggingface"))
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["AUX_ORT_PROVIDERS"] = "CPUExecutionProvider"
    env.setdefault("U2NET_HOME", os.path.join(COMFY_BASE, "models", "rembg"))
    env["PYTHONIOENCODING"] = "utf-8"
    comfy_port = str(urllib.parse.urlparse(gmf.COMFY_URL).port or 8188)
    cmd = [
        COMFY_PY,
        "-u",
        "main.py",
        "--listen",
        "127.0.0.1",
        "--port",
        comfy_port,
        "--preview-method",
        "none",
        "--offline",
        *_extra_comfy_args(),
    ]
    _COMFY_PROC = subprocess.Popen(cmd, cwd=COMFY_DIR, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    _attach_kill_on_close(_COMFY_PROC)
    with _LOCK:
        if not _JOB["running"]:
            _JOB["error"] = ""
            _JOB["message"] = "ComfyUI 시작 중... (10~20초 소요)"
    return {"ok": True, "started_pid": _COMFY_PROC.pid}


def _ensure_comfy_recovery(exc: BaseException | None = None) -> bool:
    """Attempt one ComfyUI restart+wait when a mid-batch connection failure occurs."""
    if _CANCEL.is_set() or _comfy_alive(force=True):
        return False
    if not os.path.isfile(os.path.join(COMFY_DIR, "main.py")):
        return False
    _log(f"ComfyUI 응답 끊김 감지({exc}) — 자동 재시작 후 이어서 재시도합니다...")
    _terminate_comfy()
    _invalidate_status_caches()
    _start_comfy()
    for _ in range(45):
        if _CANCEL.is_set():
            return False
        if _comfy_alive(force=True):
            _log("ComfyUI 자동 복구 완료 — 중단된 프레임을 재시도합니다.")
            return True
        time.sleep(2.0)
    return False


def _is_safe_path(p: str) -> bool:
    try:
        rp = os.path.realpath(p)
        return any(rp == root or rp.startswith(root + os.sep) for root in ALLOWED_ROOTS)
    except Exception:
        return False


def _allow_local_project_dir(pdir: str, client_ip: str):
    """Allow an explicitly opened local project folder from loopback without opening Windows system dirs."""
    global ALLOWED_ROOTS
    if client_ip not in ("127.0.0.1", "::1") or not (pdir or "").strip():
        return
    rp = os.path.realpath(pdir)
    drive_root = os.path.splitdrive(rp)[0] + os.sep
    win_dir = os.path.realpath(os.environ.get("WINDIR", r"C:\Windows"))
    if rp == drive_root or rp == win_dir or rp.startswith(win_dir + os.sep):
        return
    if rp not in ALLOWED_ROOTS:
        ALLOWED_ROOTS = (*ALLOWED_ROOTS, rp)


def _set_job(key: str, val):
    with _LOCK:
        _JOB[key] = val


def _describe_job(kind: str, params: dict) -> str:
    if kind == "setup":
        return "ComfyUI 자동 세팅"
    if kind == "illust":
        return f"스탠딩 생성(seed={params.get('seed', 42)})"
    if kind == "derived":
        slots = params.get("slots") or ["all"]
        return "표정 8종" if slots == ["expr_all"] else f"파생({','.join(slots[:2])})"
    if kind == "ai_clean" and params.get("target") == "expr":
        sl = params.get("slots") or ["all"]
        return "표정 AI정리(전체)" if sl == ["all"] else f"표정 AI정리({sl[0]} 등 {len(sl)}장)"
    if kind in ("motion", "ai_clean"):
        fr = params.get("frames") or ["all"]
        tag = "AI정리" if kind == "ai_clean" else "모션"
        return f"{tag}(전체)" if fr == ["all"] else f"{tag}({fr[0]} 등 {len(fr)}장)"
    if kind == "bbpack":
        return ".bbpack 내보내기"
    return kind


def _init_job_locked(kind: str):
    _JOB.update({
        "running": True,
        "kind": kind,
        "progress": 0,
        "total": (len(COMFY_CUSTOM_NODES) + 1 + len(COMFY_MODELS) + 2) if kind == "setup" else (1 if kind == "illust" else 0),
        "current_frame": "",
        "error": "",
        "started_at": time.time(),
    })


def _finish_job():
    next_item = None
    with _LOCK:
        if not _JOB["error"] and _JOB["kind"] == "bbpack" and _JOB["last_output"]:
            _JOB["last_bbpack"] = _JOB["last_output"]
        _JOB["completed_seq"] = _JOB.get("completed_seq", 0) + 1
        if _QUEUE and not _CANCEL.is_set():
            next_item = _QUEUE.pop(0)
            k, _, label = next_item
            _init_job_locked(k)
        else:
            _QUEUE.clear()
            _JOB["running"] = False
            _JOB["current_frame"] = ""
    if next_item:
        k, params, label = next_item
        _log(f"대기열 다음 작업 시작: {label} (남은 대기 {len(_QUEUE)}건)")
        threading.Thread(target=_JOB_RUNNERS[k], args=(params,), daemon=True).start()


def _enqueue_job(kind: str, params: dict) -> int:
    label = _describe_job(kind, params)
    with _LOCK:
        if _JOB["running"]:
            _QUEUE.append((kind, dict(params), label))
            q_len = len(_QUEUE)
            line = f"[{time.strftime('%H:%M:%S')}] [대기열 #{q_len}] 예약됨: {label}"
            _JOB["logs"] = (_JOB["logs"] + [line])[-80:]
            return q_len
        _CANCEL.clear()
        _init_job_locked(kind)
    threading.Thread(target=_JOB_RUNNERS[kind], args=(dict(params),), daemon=True).start()
    return 0


def _run_illust_job(params: dict):
    try:
        project_dir = params["project_dir"]
        assert _is_safe_path(project_dir), f"허용되지 않은 경로: {project_dir}"
        dst = gi.run_standing(project_dir, params, COMFY_DIR, log=_log, is_cancelled=_CANCEL.is_set)
        if dst:
            with _LOCK:
                _JOB["progress"] = 1
                _JOB["last_output"] = dst
    except Exception as exc:
        with _LOCK:
            _JOB["error"] = str(exc)
        _log(f"오류: {exc}")
    finally:
        gmf.release_ort_cache()
        _finish_job()


def _run_derived_job(params: dict):
    try:
        project_dir = params["project_dir"]
        assert _is_safe_path(project_dir), f"허용되지 않은 경로: {project_dir}"
        base_dir, _ = _resolve_motions_dir(project_dir)
        gi.run_derived(
            base_dir,
            params,
            COMFY_DIR,
            log=_log,
            set_total=lambda v: _set_job("total", v),
            set_progress=lambda v: _set_job("progress", v),
            set_current=lambda v: _set_job("current_frame", v),
            set_last_output=lambda v: _set_job("last_output", v),
            is_cancelled=_CANCEL.is_set,
            recover_comfy=_ensure_comfy_recovery,
        )
    except Exception as exc:
        with _LOCK:
            _JOB["error"] = str(exc)
        _log(f"오류: {exc}")
    finally:
        gmf.release_ort_cache()
        _finish_job()


def _resolve_motions_dir(project_dir: str) -> tuple[str, str]:
    """Return (base_project_dir, motions_dir), supporting both `<proj>/motions` and flat motion folders."""
    if os.path.basename(project_dir).lower() == "motions":
        return os.path.dirname(project_dir), project_dir
    sub = os.path.join(project_dir, "motions")
    has_flat = os.path.isdir(project_dir) and any(
        f.lower().endswith(".png") and "-" in f[:-4] for f in os.listdir(project_dir)
    )
    if has_flat and not os.path.isdir(sub):
        return project_dir, project_dir
    return project_dir, sub


def _run_motion_job(params: dict):
    try:
        gmf.sync_program_loras(COMFY_DIR)
        project_dir = params["project_dir"]
        assert _is_safe_path(project_dir), f"허용되지 않은 경로: {project_dir}"
        _, out_dir = _resolve_motions_dir(project_dir)
        prev_dir = os.path.join(out_dir, "_dark_preview")
        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(prev_dir, exist_ok=True)

        style = params.get("style", "medium")
        engine_key, eng = gi.resolve_engine(params.get("engine", "wai17"))
        motion_mode = (params.get("motion_mode") or ("union_pose_depth" if engine_key == "wai17" else "inpaint")).strip().lower()
        if motion_mode not in ("union_pose_depth", "inpaint"):
            motion_mode = "union_pose_depth" if engine_key == "wai17" else "inpaint"
        req_frames = params.get("frames") or ["all"]
        skip_existing = bool(params.get("skip_existing", False))
        hair_back_raw = (params.get("hair_back") or params.get("hair_part") or "").strip()
        hair_bangs_raw = (params.get("hair_bangs") or "").strip()
        hair_part = _validate_hair_tokens(hair_back_raw, allow_sub=False)
        hair_bangs_prompt = "__none__" if hair_bangs_raw == "__none__" else _validate_hair_tokens(hair_bangs_raw, allow_sub=False)
        hair_bangs = "" if hair_bangs_prompt == "__none__" else hair_bangs_prompt
        hair_sub = _validate_hair_tokens((params.get("hair_sub") or "").strip(), allow_sub=True)
        hair_part, hair_bangs, hair_sub = gmf._normalize_modular_args(hair_part, hair_sub, hair_part, hair_bangs)
        # Prevent short_twin/bob kneeling lose-4 mismatch whenever modular hair parts are attached
        if motion_mode == "inpaint" and (hair_part or hair_bangs or hair_sub) and style != "_bald_base":
            _log(f"모듈형 헤어 감지 → 좌표 일치를 위해 소체를 '_bald_base'로 자동 전환 (기존: {style})")
            style = "_bald_base"
        if style == "_bald_base" or motion_mode == "union_pose_depth":
            assert os.path.isfile(os.path.join(gmf.SEED_ROOT, "_bald_base", "bald-idle-1.png")), "_bald_base 소체가 없습니다."
        frames = gmf.order_frames_anchor_first(gmf.list_all_frames("_bald_base" if motion_mode == "union_pose_depth" else style) if req_frames == ["all"] else list(req_frames))
        hair_autonomy = (params.get("hair_autonomy") or "auto").strip().lower()
        if hair_autonomy not in ("auto", "fixed", "free"):
            hair_autonomy = "auto"
        raw_hair_prompt = params.get("hair_prompt", "silver hair, wavy hair, side-swept bangs")
        if hair_part or hair_bangs_prompt or hair_sub:
            raw_hair_prompt = gmf.compose_modular_hair_prompt(raw_hair_prompt, hair_part, hair_bangs_prompt, hair_sub)

        raw_lora_name = params.get("lora") or eng["lora_motion"]
        raw_lora_str = params.get("lora_strength")
        eff_lora_str = float(raw_lora_str if raw_lora_str not in (None, "") else (0.40 if engine_key == "wai17" else 0.9))
        args = argparse.Namespace(
            style=style,
            frames=frames,
            hair_prompt=raw_hair_prompt,
            skirt=bool(params.get("skirt", False)),
            topless=bool(params.get("topless", False)),
            body_type=params.get("body_type", "standard"),
            skirt_prompt=params.get("skirt_prompt", "teal pleated miniskirt, white waistband"),
            match_outfit=bool(params.get("match_outfit", True)),
            eye_color=params.get("eye_color", ""),
            cuff_color=params.get("cuff_color", ""),
            glove_color=params.get("glove_color", ""),
            boot_color=params.get("boot_color", ""),
            shorts_color=params.get("shorts_color", ""),
            accent_color=params.get("accent_color", ""),
            extra=params.get("extra", ""),
            free_outfit=bool(params.get("free_outfit", False)),
            chroma_bg=str(params.get("chroma_bg") or "auto").strip().lower(),
            win_pose=str(params.get("win_pose") or "default").strip(),
            lose_pose=str(params.get("lose_pose") or "default").strip(),
            ref_image=params.get("ref_image", "").strip(),
            ip_weight=float(params.get("ip_weight", 0.55 if engine_key == "wai17" else 0.45)),
            lora=raw_lora_name,
            lora_strength=eff_lora_str,
            canny_strength=float(params.get("canny_strength", 0.55)),
            denoise=float(params.get("denoise", 1.0)),
            seed=int(params.get("seed", 42)),
            hair_back=hair_part,
            hair_bangs=hair_bangs,
            hair_part=hair_part,
            hair_sub=hair_sub,
            hair_autonomy=hair_autonomy,
            split_passes=bool(params.get("split_passes", False)),
            ckpt_name=eng["ckpt"],
            cfg=eng["cfg"],
            ip_file=eng["ip_file"],
        )
        if motion_mode == "union_pose_depth":
            _log(f"모션 모드: Union Pose+Depth 자유 생성 (engine={engine_key}, lora={os.path.basename(args.lora)}@{args.lora_strength:.2f}, frames={len(frames)})")
            gum.run_union_motion_job(
                args, frames, out_dir, prev_dir,
                ckpt_name=eng["ckpt"],
                lora_name=args.lora,
                ip_file=eng["ip_file"],
                cfg=eng["cfg"],
                skip_existing=skip_existing,
                log=_log,
                set_total=lambda v: _set_job("total", v),
                set_progress=lambda v: _set_job("progress", v),
                set_current=lambda v: _set_job("current_frame", v),
                set_last_output=lambda v: _set_job("last_output", v),
                is_cancelled=_CANCEL.is_set,
            )
            if os.path.isdir(prev_dir) and any(f.endswith("_dark.png") for f in os.listdir(prev_dir)):
                n_gif = gmf.export_motion_gifs(prev_dir, out_dir)
                _log(f"완료: {len(frames)}개 요청 처리 및 {n_gif}종 GIF 갱신")
            return
        if args.hair_part or args.hair_bangs or args.hair_sub:
            args.split_passes = True
        colors = gmf.resolve_outfit_colors(args)

        work_prefix = f"bbstudio_{style}"
        ref_fn = ""
        head_ref_fn = ""
        if args.ref_image:
            assert os.path.exists(args.ref_image), f"참조 일러스트가 없습니다: {args.ref_image}"
            ref_fn = gmf.stage_ip_ref_square(args.ref_image, f"{work_prefix}_ref.png")
            if args.split_passes:
                hp_crop = 0.46 if any(k in (args.hair_prompt or "").lower() for k in ("very long", "waist", "hip", "long hair")) else 0.35
                head_ref_fn = gmf.stage_head_crop_ref(args.ref_image, f"{work_prefix}_headref.png", crop_frac=hp_crop)
        anchor_fn = ""
        anc_p1, anc_p2 = "", ""

        with _LOCK:
            _JOB["total"] = len(frames)
            _JOB["progress"] = 0

        for idx, fr in enumerate(frames, 1):
            if _CANCEL.is_set():
                _log(f"중지됨 ({idx - 1}/{len(frames)})")
                break
            out_png = gmf.motion_frame_path(out_dir, fr, create_dir=True)
            existing_png = gmf.motion_frame_path(out_dir, fr)
            prev_png = os.path.join(prev_dir, f"{fr}_dark.png")
            with _LOCK:
                _JOB["current_frame"] = fr
            if skip_existing and os.path.exists(existing_png):
                with _LOCK:
                    _JOB["progress"] = idx
                _log(f"[{idx}/{len(frames)}] 스킵: {fr}")
                continue
            if args.split_passes:
                _hp_tag = "+".join(x for x in (args.hair_part, args.hair_bangs, args.hair_sub) if x)
                _auto_tag = f" · {args.hair_autonomy}" if (style == "_bald_base" and args.hair_part) else ""
                _log(f"[{idx}/{len(frames)}] 워크플로우 2(2-Pass{f' · {_hp_tag}' if _hp_tag else ''}{_auto_tag}) 실행 중: {fr} (seed={args.seed})")
                try:
                    gen_path, anc_p1, anc_p2, ctx, _, _ = gmf.run_split_frame(
                        args, colors, fr, work_prefix, ref_fn, head_ref_fn, anc_p1, anc_p2,
                    )
                except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
                    if _ensure_comfy_recovery(exc):
                        gen_path, anc_p1, anc_p2, ctx, _, _ = gmf.run_split_frame(
                            args, colors, fr, work_prefix, ref_fn, head_ref_fn, anc_p1, anc_p2,
                        )
                    else:
                        raise
            else:
                idle_p = gmf.motion_frame_path(out_dir, "idle-1")
                if not anchor_fn and fr != "idle-1" and os.path.isfile(idle_p):
                    anchor_fn = gmf.stage_ip_ref_square(idle_p, f"{work_prefix}_anchor.png")
                cur_anchor = "" if fr == "idle-1" else anchor_fn
                _log(f"[{idx}/{len(frames)}] 워크플로우 2 실행 중: {fr} (seed={args.seed})")
                base_fn, mask_fn, canny_fn, ctx = gmf.prepare_inputs(
                    style,
                    fr,
                    args.skirt,
                    work_prefix,
                    skirt_rgb=colors["skirt_rgb"],
                    match_outfit=args.match_outfit,
                    hair_prompt=args.hair_prompt,
                    eye_rgb=colors["eye_rgb"],
                    cuff_rgb=colors["cuff_rgb"],
                    glove_rgb=colors["glove_rgb"],
                    boot_rgb=colors["boot_rgb"],
                    topless=args.topless,
                    body_type=args.body_type,
                    shorts_rgb=colors["shorts_rgb"],
                    trim_rgb=colors["trim_rgb"],
                    sole_rgb=colors["sole_rgb"],
                    extra_prompt=getattr(args, "extra", ""),
                )
                try:
                    gen_path = gmf.run_comfy(base_fn, mask_fn, canny_fn, ref_fn, fr, args, has_eyes=ctx["has_eyes"], anchor_fn=cur_anchor)
                except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
                    if _ensure_comfy_recovery(exc):
                        gen_path = gmf.run_comfy(base_fn, mask_fn, canny_fn, ref_fn, fr, args, has_eyes=ctx["has_eyes"], anchor_fn=cur_anchor)
                    else:
                        raise
            gmf.composite_output(ctx, gen_path, args.skirt, out_png, prev_png, topless=args.topless)
            bak_p = os.path.join(out_dir, "_before_ai", f"{fr}.png")
            if os.path.isfile(bak_p):
                os.remove(bak_p)
            with _LOCK:
                _JOB["progress"] = idx
                _JOB["last_output"] = prev_png

        if os.path.isdir(prev_dir) and any(f.endswith("_dark.png") for f in os.listdir(prev_dir)):
            n_gif = gmf.export_motion_gifs(prev_dir, out_dir)
            _log(f"완료: {len(frames)}개 요청 처리 및 {n_gif}종 GIF 갱신")
    except Exception as exc:
        with _LOCK:
            _JOB["error"] = str(exc)
        _log(f"오류: {exc}")
    finally:
        gmf.release_ort_cache()
        _finish_job()


def _resolve_expr_dir(base_dir: str) -> str:
    new_dir = gi.project_illust_dirs(base_dir)["expressions"]
    old_dir = os.path.join(base_dir, "derived")
    expr_slots = [s[0] for s in gi.DERIVED_SLOTS if s[2] == "expr"]
    if any(os.path.isfile(os.path.join(new_dir, f"{s}.png")) for s in expr_slots):
        return new_dir
    if any(os.path.isfile(os.path.join(old_dir, f"{s}.png")) for s in expr_slots):
        return old_dir
    return new_dir


def _run_ai_clean_expr(base_dir: str, params: dict):
    expr_dir = _resolve_expr_dir(base_dir)
    bak_dir = os.path.join(expr_dir, "_before_ai")
    expr_slots = [s[0] for s in gi.DERIVED_SLOTS if s[2] == "expr"]
    req = params.get("slots") or ["all"]
    targets = [s for s in (expr_slots if req == ["all"] else req) if os.path.isfile(os.path.join(expr_dir, f"{s}.png"))]
    assert targets, "정리할 생성된 표정 이미지가 없습니다."

    mdl = gmf.ensure_birefnet_toonout_model(COMFY_DIR, log=_log, is_cancelled=_CANCEL.is_set)
    gmf.ensure_isnet_anime_model(COMFY_DIR, log=_log, is_cancelled=_CANCEL.is_set)
    with _LOCK:
        _JOB["total"] = len(targets)
        _JOB["progress"] = 0

    neutral_p = os.path.join(expr_dir, "01_neutral.png")
    neutral_alpha = None
    for idx, sid in enumerate(targets, 1):
        if _CANCEL.is_set():
            _log(f"표정 AI 배경 정리 중지됨 ({idx - 1}/{len(targets)})")
            break
        out_png = os.path.join(expr_dir, f"{sid}.png")
        bak_png = os.path.join(bak_dir, f"{sid}.png")
        with _LOCK:
            _JOB["current_frame"] = sid
        _log(f"[{idx}/{len(targets)}] 표정 CPU AI 배경 정리 중: {sid}")
        if sid != "01_neutral" and neutral_alpha is None:
            neutral_alpha = gi.load_expr_alpha(neutral_p)
        gi.ai_clean_expr_file(out_png, mdl, backup_path=bak_png, anchor_alpha=(None if sid == "01_neutral" else neutral_alpha))
        if sid == "01_neutral":
            neutral_alpha = gi.load_expr_alpha(out_png)
        with _LOCK:
            _JOB["progress"] = idx
            _JOB["last_output"] = out_png

    sheet_p = gi.assemble_expressions_sheet(expr_dir)
    _log(f"표정 AI 배경 정리 완료 ({len(targets)}종)" + (" · expressions_sheet.png 갱신" if sheet_p else ""))


def _run_ai_clean_job(params: dict):
    try:
        project_dir = params["project_dir"]
        assert _is_safe_path(project_dir), f"허용되지 않은 경로: {project_dir}"
        base_dir, out_dir = _resolve_motions_dir(project_dir)
        if params.get("target") == "expr":
            _run_ai_clean_expr(base_dir, params)
            return

        prev_dir = os.path.join(out_dir, "_dark_preview")
        bak_dir = os.path.join(out_dir, "_before_ai")
        os.makedirs(prev_dir, exist_ok=True)

        style = params.get("style", "medium")
        skirt = bool(params.get("skirt", False))
        topless = bool(params.get("topless", False))
        body_type = params.get("body_type", "standard")
        req_frames = params.get("frames") or ["all"]
        found_map = gmf.iter_motion_frame_files(out_dir)
        if req_frames == ["all"]:
            frames = sorted(found_map.keys())
        else:
            frames = [fr for fr in req_frames if fr in found_map]
        assert frames, "정리할 완료된 모션 프레임 PNG가 없습니다."

        mdl = gmf.ensure_birefnet_toonout_model(COMFY_DIR, log=_log, is_cancelled=_CANCEL.is_set)
        gmf.ensure_isnet_anime_model(COMFY_DIR, log=_log, is_cancelled=_CANCEL.is_set)
        with _LOCK:
            _JOB["total"] = len(frames)
            _JOB["progress"] = 0

        forehead_open = gmf.is_forehead_open(params.get("hair_prompt", ""))
        for idx, fr in enumerate(frames, 1):
            if _CANCEL.is_set():
                _log(f"AI 배경 정리 중지됨 ({idx - 1}/{len(frames)})")
                break
            out_png = found_map[fr]
            prev_png = os.path.join(prev_dir, f"{fr}_dark.png")
            bak_png = os.path.join(bak_dir, f"{fr}.png")
            with _LOCK:
                _JOB["current_frame"] = fr
            _log(f"[{idx}/{len(frames)}] CPU AI 배경 정리 중: {fr}")
            gmf.ai_clean_frame_file(
                out_png, prev_png, mdl, style=style, frame=fr,
                skirt=skirt, backup_path=bak_png, topless=topless, body_type=body_type,
                forehead_open=forehead_open,
            )
            with _LOCK:
                _JOB["progress"] = idx
                _JOB["last_output"] = prev_png

        if os.path.isdir(prev_dir) and any(f.endswith("_dark.png") for f in os.listdir(prev_dir)):
            n_gif = gmf.export_motion_gifs(prev_dir, out_dir)
            _log(f"AI 배경 정리 완료: {len(frames)}프레임 처리 및 {n_gif}종 GIF 갱신")
    except Exception as exc:
        with _LOCK:
            _JOB["error"] = str(exc)
        _log(f"오류: {exc}")
    finally:
        gmf.release_ort_cache()
        _finish_job()


def _ai_revert_frames(params: dict) -> int:
    project_dir = params["project_dir"]
    assert _is_safe_path(project_dir), f"허용되지 않은 경로: {project_dir}"
    base_dir, out_dir = _resolve_motions_dir(project_dir)
    is_expr = params.get("target") == "expr"
    if is_expr:
        new_expr = gi.project_illust_dirs(base_dir)["expressions"]
        old_expr = os.path.join(base_dir, "derived")
        dst_dir = new_expr if os.path.isdir(os.path.join(new_expr, "_before_ai")) or not os.path.isdir(os.path.join(old_expr, "_before_ai")) else old_expr
    else:
        dst_dir = out_dir
    bak_dir = os.path.join(dst_dir, "_before_ai")
    if not os.path.isdir(bak_dir):
        return 0
    req = params.get("slots" if is_expr else "frames") or ["all"]
    targets = (
        sorted(fn[:-4] for fn in os.listdir(bak_dir) if fn.lower().endswith(".png"))
        if req == ["all"]
        else [name for name in req if os.path.isfile(os.path.join(bak_dir, f"{name}.png"))]
    )
    prev_dir = os.path.join(out_dir, "_dark_preview")
    restored = 0
    for name in targets:
        bak_png = os.path.join(bak_dir, f"{name}.png")
        out_png = os.path.join(dst_dir, f"{name}.png") if is_expr else gmf.motion_frame_path(out_dir, name, create_dir=True)
        if os.path.isfile(bak_png):
            shutil.copy2(bak_png, out_png)
            if not is_expr:
                gmf.write_dark_preview(out_png, os.path.join(prev_dir, f"{name}_dark.png"))
            os.remove(bak_png)
            restored += 1
    if os.path.isdir(bak_dir) and not os.listdir(bak_dir):
        os.rmdir(bak_dir)
    if restored:
        if is_expr:
            gi.assemble_expressions_sheet(dst_dir)
        elif os.path.isdir(prev_dir) and any(f.endswith("_dark.png") for f in os.listdir(prev_dir)):
            gmf.export_motion_gifs(prev_dir, out_dir)
    return restored


def _extract_from_ref(ref_path: str) -> dict:
    assert _is_safe_path(ref_path) and os.path.isfile(ref_path), f"이미지를 찾을 수 없습니다: {ref_path}"
    return gi.extract_from_ref(ref_path)


def _delete_project_png(body: dict) -> dict:
    pdir = (body.get("project_dir") or DEFAULT_PROJECT_DIR).strip()
    target_kind = (body.get("target") or "").strip()
    assert pdir and _is_safe_path(pdir), "허용되지 않은 프로젝트 경로"
    base_dir, motions_dir = _resolve_motions_dir(pdir)

    if target_kind in ("expr_all", "motion_all"):
        with _LOCK:
            if _JOB["running"]:
                raise RuntimeError("작업 진행 중에는 전체 삭제할 수 없습니다.")
        removed = 0
        if target_kind == "expr_all":
            names = [f"{s[0]}.png" for s in gi.DERIVED_SLOTS if s[2] == "expr"] + ["expressions_sheet.png"]
            for expr_dir in (gi.project_illust_dirs(base_dir)["expressions"], os.path.join(base_dir, "derived")):
                for fn in names:
                    for p in (os.path.join(expr_dir, fn), os.path.join(expr_dir, fn + ".json")):
                        if os.path.isfile(p):
                            os.remove(p)
                            removed += 1
                bak_dir = os.path.join(expr_dir, "_before_ai")
                if os.path.isdir(bak_dir):
                    shutil.rmtree(bak_dir, ignore_errors=True)
        else:
            for fp in gmf.iter_motion_frame_files(motions_dir).values():
                for p in (fp, fp + ".json"):
                    if os.path.isfile(p):
                        os.remove(p)
                        removed += 1
            if os.path.isdir(motions_dir):
                for sub in list(os.listdir(motions_dir)):
                    sp = os.path.join(motions_dir, sub)
                    if sub in ("_dark_preview", "_motion_gifs", "_before_ai") and os.path.isdir(sp):
                        shutil.rmtree(sp, ignore_errors=True)
                    elif not sub.startswith("_") and os.path.isdir(sp) and not os.listdir(sp):
                        os.rmdir(sp)
        return {"ok": True, "count": removed}

    target = (body.get("path") or "").strip()
    assert target and _is_safe_path(target), "허용되지 않은 파일 경로"
    rp_target = os.path.realpath(target)
    rp_bases = [os.path.realpath(base_dir), os.path.realpath(pdir)]
    assert any(
        os.path.commonpath([rp_target, b]) == b and rp_target != b for b in rp_bases
    ), "프로젝트 폴더 밖의 파일은 삭제할 수 없습니다."
    assert rp_target.lower().endswith(".png") and os.path.isfile(rp_target), f"삭제할 PNG 파일이 없습니다: {target}"

    os.remove(rp_target)
    if os.path.isfile(rp_target + ".json"):
        os.remove(rp_target + ".json")

    # Sync fighting_pose.png fallback when a fighting_pose_seed*.png candidate is deleted
    parent = os.path.dirname(rp_target)
    fn = os.path.basename(rp_target)
    fight_parents = {
        os.path.normcase(os.path.realpath(gi.project_illust_dirs(base_dir)["fighting"])),
        os.path.normcase(os.path.realpath(os.path.join(base_dir, "derived"))),
    }
    if os.path.normcase(parent) in fight_parents and fn.startswith("fighting_pose_seed"):
        fp = os.path.join(parent, "fighting_pose.png")
        seeds = [
            os.path.join(parent, f)
            for f in os.listdir(parent)
            if f.lower().endswith(".png") and f.startswith("fighting_pose_seed") and os.path.isfile(os.path.join(parent, f))
        ]
        if seeds:
            latest = max(seeds, key=os.path.getmtime)
            shutil.copy2(latest, fp)
            if os.path.isfile(latest + ".json"):
                shutil.copy2(latest + ".json", fp + ".json")
            elif os.path.isfile(fp + ".json"):
                os.remove(fp + ".json")
        else:
            for p in (fp, fp + ".json"):
                if os.path.isfile(p):
                    os.remove(p)
    return {"ok": True, "deleted": rp_target}


def _project_state_path(base_dir: str) -> str:
    return os.path.join(base_dir, "studio_project.json")


def _read_project_state(base_dir: str) -> dict | None:
    p = _project_state_path(base_dir)
    if os.path.isfile(p):
        try:
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else None
        except Exception:
            return None
    return None


def _write_project_state(base_dir: str, state_data: dict):
    os.makedirs(base_dir, exist_ok=True)
    with open(_project_state_path(base_dir), "w", encoding="utf-8") as f:
        json.dump(state_data, f, ensure_ascii=False, indent=2)


def _save_edited_png(img_path: str, png_bytes: bytes, project_dir: str, kind: str) -> dict:
    assert img_path and _is_safe_path(img_path), "허용되지 않은 이미지 경로"
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n"), "올바른 PNG 데이터가 아닙니다."
    base_dir, motions_dir = _resolve_motions_dir(project_dir or os.path.dirname(img_path))
    assert _is_safe_path(base_dir), "허용되지 않은 프로젝트 경로"

    parent_dir = os.path.dirname(img_path)
    stem = os.path.splitext(os.path.basename(img_path))[0]
    bak_dir = os.path.join(motions_dir if kind == "frame" else parent_dir, "_before_ai")
    os.makedirs(bak_dir, exist_ok=True)
    bak_png = os.path.join(bak_dir, f"{stem}.png")
    if os.path.isfile(img_path) and not os.path.isfile(bak_png):
        shutil.copy2(img_path, bak_png)

    with open(img_path, "wb") as f:
        f.write(png_bytes)

    if kind == "expr":
        gi.assemble_expressions_sheet(parent_dir)
    elif kind == "frame":
        prev_dir = os.path.join(motions_dir, "_dark_preview")
        os.makedirs(prev_dir, exist_ok=True)
        prev_png = os.path.join(prev_dir, f"{stem}_dark.png")
        gmf.write_dark_preview(img_path, prev_png)
        if any(fn.endswith("_dark.png") for fn in os.listdir(prev_dir)):
            gmf.export_motion_gifs(prev_dir, motions_dir)
    return {"ok": True, "path": img_path, "backup_path": bak_png if os.path.isfile(bak_png) else ""}


def _scan_project(project_dir: str, style: str) -> dict:
    assert _is_safe_path(project_dir), "허용되지 않은 경로"
    base_dir, motions_dir = _resolve_motions_dir(project_dir)
    prev_dir = os.path.join(motions_dir, "_dark_preview")
    gif_dir = os.path.join(motions_dir, "_motion_gifs")

    dirs = gi.project_illust_dirs(base_dir)
    illusts = []
    seen_illust_paths: set[str] = set()
    _comfy_tmp_re = re.compile(r"^(?:0[1-8]_[a-z]+|fighting_pose|illust)_\d+_\d+_\.png$", re.IGNORECASE)
    for folder in dict.fromkeys([dirs["standing"], base_dir, project_dir]):
        if os.path.isdir(folder):
            allow_hyphen = os.path.normcase(os.path.realpath(folder)) == os.path.normcase(os.path.realpath(dirs["standing"]))
            for fn in sorted(os.listdir(folder)):
                if fn.lower().endswith(".png") and not fn.startswith(".") and not _comfy_tmp_re.match(fn):
                    p = os.path.join(folder, fn)
                    rp = os.path.normcase(os.path.realpath(p))
                    if os.path.isfile(p) and (allow_hyphen or "-" not in fn[:-4]) and rp not in seen_illust_paths:
                        seen_illust_paths.add(rp)
                        illusts.append({"name": fn, "path": p, "mtime": os.path.getmtime(p)})

    all_frames = gmf.list_all_frames(style) if os.path.isdir(os.path.join(gmf.SEED_ROOT, style)) else []
    bak_dir = os.path.join(motions_dir, "_before_ai")
    frames = []
    for fr in all_frames:
        out_p = gmf.motion_frame_path(motions_dir, fr)
        prev_p = os.path.join(prev_dir, f"{fr}_dark.png")
        bak_p = os.path.join(bak_dir, f"{fr}.png")
        motion = fr.rsplit("-", 1)[0] if "-" in fr else fr
        frames.append({
            "frame": fr,
            "motion": motion,
            "exists": os.path.exists(out_p),
            "out_path": out_p,
            "preview_path": prev_p if os.path.exists(prev_p) else "",
            "backup_path": bak_p if os.path.isfile(bak_p) else "",
            "mtime": os.path.getmtime(prev_p) if os.path.exists(prev_p) else (os.path.getmtime(out_p) if os.path.exists(out_p) else 0),
        })

    gifs = []
    if os.path.isdir(gif_dir):
        for fn in sorted(os.listdir(gif_dir)):
            if fn.lower().endswith(".gif"):
                p = os.path.join(gif_dir, fn)
                gifs.append({"motion": fn[:-4], "path": p, "mtime": os.path.getmtime(p)})

    legacy_derived = os.path.join(base_dir, "derived")
    derived = []
    for sid, label, kind, tag in gi.DERIVED_SLOTS:
        p = gi.find_derived_file(base_dir, sid)
        bak_ep = ""
        if kind == "expr":
            cand_b = os.path.join(os.path.dirname(p), "_before_ai", f"{sid}.png")
            if os.path.isfile(cand_b):
                bak_ep = cand_b
        derived.append({
            "slot": sid,
            "label": label,
            "kind": kind,
            "prompt": tag,
            "exists": os.path.exists(p),
            "path": p if os.path.exists(p) else "",
            "backup_path": bak_ep,
            "mtime": os.path.getmtime(p) if os.path.exists(p) else 0,
        })
    sheet_p = gi.find_derived_file(base_dir, "expressions_sheet", "expressions_sheet.png")
    fighting_poses = []
    seen_fight: set[str] = set()
    for fdir in dict.fromkeys([dirs["fighting"], legacy_derived]):
        if os.path.isdir(fdir):
            for fn in sorted(os.listdir(fdir)):
                if fn.lower().endswith(".png") and fn.startswith("fighting_pose_seed"):
                    p = os.path.join(fdir, fn)
                    rp = os.path.normcase(os.path.realpath(p))
                    if rp not in seen_fight:
                        seen_fight.add(rp)
                        fighting_poses.append({"name": fn, "path": p, "mtime": os.path.getmtime(p)})
    if not fighting_poses:
        fp = gi.find_derived_file(base_dir, "fighting_pose", "fighting_pose.png")
        if os.path.isfile(fp):
            fighting_poses.append({"name": "fighting_pose.png", "path": fp, "mtime": os.path.getmtime(fp)})

    ai_backup_frames = (
        sorted(fn[:-4] for fn in os.listdir(bak_dir) if fn.lower().endswith(".png"))
        if os.path.isdir(bak_dir)
        else []
    )
    ai_backup_exprs = sorted({
        fn[:-4]
        for ed in (dirs["expressions"], legacy_derived)
        for bd in (os.path.join(ed, "_before_ai"),)
        if os.path.isdir(bd)
        for fn in os.listdir(bd)
        if fn.lower().endswith(".png")
    })

    return {
        "project_dir": base_dir,
        "motions_dir": motions_dir,
        "illusts": illusts,
        "fighting_poses": fighting_poses,
        "derived": derived,
        "expressions_sheet": sheet_p if os.path.exists(sheet_p) else "",
        "expressions_sheet_mtime": os.path.getmtime(sheet_p) if os.path.exists(sheet_p) else 0,
        "frames": frames,
        "gifs": gifs,
        "ai_backup_frames": ai_backup_frames,
        "ai_backup_exprs": ai_backup_exprs,
        "project_state": _read_project_state(base_dir),
    }


def _is_client_disconnect(exc: BaseException | None) -> bool:
    return isinstance(exc, (ConnectionAbortedError, ConnectionResetError, BrokenPipeError)) or (
        isinstance(exc, OSError) and getattr(exc, "winerror", None) in (10053, 10054)
    )


class _StudioHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        if _is_client_disconnect(sys.exc_info()[1]):
            return
        super().handle_error(request, client_address)


def _save_default_project_dir(abs_p: str):
    global DEFAULT_PROJECT_DIR, ALLOWED_ROOTS
    DEFAULT_PROJECT_DIR = abs_p
    rp = os.path.realpath(abs_p)
    if rp not in ALLOWED_ROOTS:
        ALLOWED_ROOTS = (*ALLOWED_ROOTS, rp)
    _write_studio_config({"project_dir": abs_p})


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_bytes(
        self,
        body: bytes,
        content_type: str,
        status: int = 200,
        extra_headers: dict[str, str] | None = None,
    ):
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except Exception as exc:
            if not _is_client_disconnect(exc):
                raise

    def _send_json(self, data: dict, status: int = 200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status=status)

    def _read_json(self) -> dict:
        ln = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(ln) if ln > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)

        if parsed.path in ("/", "/guide"):
            fname = "사용설명서.html" if parsed.path == "/guide" else "bloomblow_studio.html"
            html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), fname)
            with open(html_path, "rb") as f:
                body = f.read()
            self._send_bytes(body, "text/html; charset=utf-8")
            return

        if parsed.path == "/api/status":
            styles, setup_missing = _get_cached_status_meta()
            with _LOCK:
                job_snap = dict(_JOB)
                q_snap = [lbl for _, _, lbl in _QUEUE]
            job_snap["elapsed"] = round(time.time() - job_snap["started_at"], 1) if job_snap["running"] and job_snap.get("started_at") else 0.0
            comfy_up = _comfy_alive()
            comfy_booting = (not comfy_up) and (_COMFY_PROC is not None) and (_COMFY_PROC.poll() is None)
            comfy_mode, comfy_args = _get_comfy_vram_config()
            self._send_json({
                "comfy_running": comfy_up,
                "comfy_starting": comfy_booting,
                "comfy_dir": COMFY_DIR,
                "comfy_mode": comfy_mode,
                "comfy_args": comfy_args,
                "comfy_presets": COMFY_VRAM_PRESETS,
                "setup_missing": setup_missing,
                "styles": styles,
                "hair_parts": _scan_hair_parts(),
                "pose_variants": gum.load_pose_variants(),
                "colors": list(gmf.SKIRT_COLORS.keys()),
                "default_project_dir": DEFAULT_PROJECT_DIR,
                "job": job_snap,
                "queue": q_snap,
            })
            return

        if parsed.path == "/api/extract_ref":
            try:
                p = qs.get("path", [""])[0]
                self._send_json(_extract_from_ref(p))
            except Exception as exc:
                self._send_json({"error": str(exc)}, 400)
            return

        if parsed.path == "/api/project":
            try:
                pdir = (qs.get("project_dir", [DEFAULT_PROJECT_DIR])[0] or "").strip() or DEFAULT_PROJECT_DIR
                style = qs.get("style", ["medium"])[0]
                _allow_local_project_dir(pdir, self.client_address[0])
                scan_res = _scan_project(pdir, style)
                abs_p = os.path.abspath(pdir)
                if (
                    qs.get("save", ["0"])[0] == "1"
                    and self.client_address[0] in ("127.0.0.1", "::1")
                    and os.path.normcase(abs_p) != os.path.normcase(os.path.abspath(DEFAULT_PROJECT_DIR))
                ):
                    _save_default_project_dir(abs_p)
                self._send_json(scan_res)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 400)
            return

        if parsed.path in ("/api/image", "/api/download"):
            img_path = qs.get("path", [""])[0]
            if not img_path or not _is_safe_path(img_path) or not os.path.isfile(img_path):
                self.send_error(404)
                return
            mime, _ = mimetypes.guess_type(img_path)
            with open(img_path, "rb") as f:
                data = f.read()
            if parsed.path == "/api/download":
                fn = os.path.basename(img_path).replace('"', "")
                extra = {"Content-Disposition": f'attachment; filename="{fn}"'}
            else:
                has_mtime = bool(qs.get("t", [""])[0].strip())
                extra = {"Cache-Control": "private, max-age=300" if has_mtime else "no-store"}
            self._send_bytes(data, mime or "application/octet-stream", extra_headers=extra)
            return

        self.send_error(404)

    def _read_raw_body(self, max_bytes: int = 256 * 1024 * 1024) -> bytes:
        ln = int(self.headers.get("Content-Length", "0"))
        assert 0 < ln <= max_bytes, f"허용되지 않은 업로드 크기: {ln}"
        return self.rfile.read(ln)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)

        if parsed.path == "/api/image/save":
            try:
                raw_png = self._read_raw_body(64 * 1024 * 1024)
                img_path = qs.get("path", [""])[0]
                kind = qs.get("kind", [""])[0]
                pdir = qs.get("project_dir", [DEFAULT_PROJECT_DIR])[0]
                _allow_local_project_dir(pdir, self.client_address[0])
                self._send_json(_save_edited_png(img_path, raw_png, pdir, kind))
            except Exception as exc:
                self._send_json({"error": str(exc)}, 400)
            return

        if parsed.path == "/api/bbpack/import":
            with _LOCK:
                if _JOB["running"]:
                    self._send_json({"error": "작업 진행 중에는 .bbpack을 불러올 수 없습니다."}, 409)
                    return
            try:
                raw_zip = self._read_raw_body(256 * 1024 * 1024)
                pdir = (qs.get("project_dir", [DEFAULT_PROJECT_DIR])[0] or "").strip() or DEFAULT_PROJECT_DIR
                _allow_local_project_dir(pdir, self.client_address[0])
                assert _is_safe_path(pdir), "허용되지 않은 프로젝트 경로"
                base_dir, motions_dir = _resolve_motions_dir(pdir)
                res = gi.import_bbpack(raw_zip, base_dir, motions_dir, log=_log)
                _write_project_state(base_dir, res["project_state"])
                self._send_json(res)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 400)
            return

        try:
            body = self._read_json()
        except Exception as exc:
            self._send_json({"error": f"잘못된 JSON: {exc}"}, 400)
            return

        if parsed.path == "/api/browse_dir":
            if self.client_address[0] not in ("127.0.0.1", "::1"):
                self._send_json({"error": "로컬 PC 브라우저에서만 폴더 탐색기를 열 수 있습니다."}, 403)
                return
            try:
                chosen = _browse_local_folder(body.get("initial_dir") or "", body.get("title") or "폴더 선택")
                self._send_json({"ok": True, "path": chosen, "cancelled": not bool(chosen)})
            except Exception as exc:
                self._send_json({"error": str(exc)}, 400)
            return

        if parsed.path == "/api/comfy/start":
            try:
                self._send_json(_start_comfy())
            except Exception as exc:
                self._send_json({"error": str(exc)}, 400)
            return

        if parsed.path == "/api/comfy/config":
            try:
                mode, args_list = _apply_comfy_config(
                    body.get("comfy_mode") or "balanced",
                    body.get("comfy_args") or "",
                )
                self._send_json({
                    "ok": True,
                    "comfy_mode": mode,
                    "comfy_args": args_list,
                    "restart_needed": _comfy_alive(force=True),
                    "managed_proc": (_COMFY_PROC is not None and _COMFY_PROC.poll() is None),
                })
            except Exception as exc:
                self._send_json({"error": str(exc)}, 400)
            return

        if parsed.path == "/api/comfy/restart":
            with _LOCK:
                if _JOB["running"]:
                    self._send_json({"error": "작업 진행 중에는 ComfyUI를 재시작할 수 없습니다."}, 409)
                    return
            try:
                was_external = _comfy_alive(force=True) and (_COMFY_PROC is None or _COMFY_PROC.poll() is not None)
                if was_external:
                    self._send_json({"ok": False, "external": True, "error": "스튜디오 밖에서 직접 실행한 ComfyUI입니다. 외부 ComfyUI 창을 닫은 뒤 'ComfyUI 시작'을 눌러주세요."}, 409)
                    return
                _terminate_comfy()
                _invalidate_status_caches()
                res = _start_comfy()
                res["restarted"] = True
                self._send_json(res)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 400)
            return

        if parsed.path == "/api/comfy/setup":
            try:
                cd = _apply_comfy_dir(body.get("comfy_dir") or COMFY_DIR)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 400)
                return
            queued = _enqueue_job("setup", {"comfy_dir": cd})
            self._send_json({"ok": True, "comfy_dir": cd, "missing": _check_comfy_deps(cd), "queued": queued})
            return

        if parsed.path == "/api/workflow/cancel":
            with _LOCK:
                cleared = len(_QUEUE)
                _QUEUE.clear()
            _CANCEL.set()
            if cleared:
                _log(f"중지 요청됨 (대기열 {cleared}건 비움)")
            self._send_json({"ok": True, "cleared": cleared})
            return

        if parsed.path == "/api/workflow/gifs":
            try:
                pdir = body.get("project_dir", DEFAULT_PROJECT_DIR)
                assert _is_safe_path(pdir), "허용되지 않은 경로"
                _, motions_dir = _resolve_motions_dir(pdir)
                prev_dir = os.path.join(motions_dir, "_dark_preview")
                n = gmf.export_motion_gifs(prev_dir, motions_dir)
                self._send_json({"ok": True, "count": n})
            except Exception as exc:
                self._send_json({"error": str(exc)}, 400)
            return

        if parsed.path == "/api/workflow/ai_revert":
            with _LOCK:
                if _JOB["running"]:
                    self._send_json({"error": "모션/AI 작업 진행 중에는 원복할 수 없습니다."}, 409)
                    return
            try:
                cnt = _ai_revert_frames(body)
                self._send_json({"ok": True, "count": cnt})
            except Exception as exc:
                self._send_json({"error": str(exc)}, 400)
            return

        if parsed.path == "/api/project/delete":
            try:
                self._send_json(_delete_project_png(body))
            except RuntimeError as exc:
                self._send_json({"error": str(exc)}, 409)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 400)
            return

        if parsed.path == "/api/project/state":
            try:
                pdir = (body.get("project_dir") or DEFAULT_PROJECT_DIR).strip()
                _allow_local_project_dir(pdir, self.client_address[0])
                assert _is_safe_path(pdir), "허용되지 않은 프로젝트 경로"
                base_dir, _ = _resolve_motions_dir(pdir)
                st_data = body.get("state")
                assert isinstance(st_data, dict), "잘못된 project_state"
                _write_project_state(base_dir, st_data)
                self._send_json({"ok": True})
            except Exception as exc:
                self._send_json({"error": str(exc)}, 400)
            return

        if parsed.path in ("/api/workflow/illust", "/api/workflow/derived", "/api/workflow/motion", "/api/workflow/ai_clean", "/api/workflow/bbpack"):
            kind = parsed.path.rsplit("/", 1)[-1]
            queued = _enqueue_job(kind, body)
            self._send_json({"ok": True, "queued": queued})
            return

        self.send_error(404)


def _run_bbpack_job(params: dict):
    try:
        project_dir = params["project_dir"]
        assert _is_safe_path(project_dir), f"허용되지 않은 경로: {project_dir}"
        base_dir, motions_dir = _resolve_motions_dir(project_dir)

        standing_path = (params.get("standing_path") or "").strip()
        assert standing_path and _is_safe_path(standing_path) and os.path.isfile(standing_path), "스탠딩 일러스트가 선택되지 않았습니다."
        fighting_req = (params.get("fighting_path") or "").strip()
        fighting_path = (
            fighting_req
            if (fighting_req and _is_safe_path(fighting_req) and os.path.isfile(fighting_req))
            else gi.find_derived_file(base_dir, "fighting_pose", "fighting_pose.png")
        )

        out_bbpack = gi.build_bbpack(
            base_dir,
            motions_dir,
            params,
            standing_path,
            fighting_path=fighting_path,
            log=_log,
            set_total=lambda v: _set_job("total", v),
            set_progress=lambda v: _set_job("progress", v),
            is_cancelled=_CANCEL.is_set,
        )
        if out_bbpack:
            with _LOCK:
                _JOB["last_output"] = out_bbpack
    except Exception as exc:
        with _LOCK:
            _JOB["error"] = str(exc)
        _log(f"오류: {exc}")
    finally:
        gmf.release_ort_cache()
        _finish_job()


_JOB_RUNNERS = {
    "setup": _run_setup_job,
    "illust": _run_illust_job,
    "derived": _run_derived_job,
    "motion": _run_motion_job,
    "ai_clean": _run_ai_clean_job,
    "bbpack": _run_bbpack_job,
}


def main():
    p = argparse.ArgumentParser(description="BloomBlow Studio Web GUI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8788)
    p.add_argument("--no-open", action="store_true")
    args = p.parse_args()
    gmf.sync_program_loras(COMFY_DIR)
    server = _StudioHTTPServer((args.host, args.port), StudioHandler)
    url = f"http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}/"
    print(f"BloomBlow Studio running at {url}", flush=True)
    print(f"  ComfyUI : {COMFY_DIR}", flush=True)
    print(f"  Python  : {COMFY_PY}", flush=True)
    print(f"  the-seed: {gmf.SEED_ROOT}", flush=True)
    print(f"  LoRAs   : {gmf.PROGRAM_LORA_DIR}", flush=True)
    if not args.no_open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    atexit.register(_terminate_comfy)
    for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, lambda *_a: threading.Thread(target=server.shutdown, daemon=True).start())
            except Exception:
                pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        _terminate_comfy()


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--pick-dir":
        _init = sys.argv[2] if len(sys.argv) > 2 else ""
        _ttl = sys.argv[3] if len(sys.argv) > 3 else "폴더 선택"
        sys.stdout.buffer.write(_pick_dir_native(_init, _ttl).encode("utf-8"))
        sys.stdout.buffer.flush()
    else:
        main()
