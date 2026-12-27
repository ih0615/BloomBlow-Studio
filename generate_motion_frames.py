"""End-to-end automated BloomBlow motion-frame generator (the-seed + ComfyUI motion LoRA + pixel composite)."""

import argparse
import gc
import http.client
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid

import cv2
import numpy as np
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))


def _first_existing(env_key: str, *candidates: str) -> str:
    val = os.environ.get(env_key, "").strip()
    if val:
        return val
    for c in candidates:
        if os.path.exists(c):
            return os.path.abspath(c)
    return os.path.abspath(candidates[-1])


COMFY_URL = os.environ.get("BLOOMBLOW_COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
COMFY_ROOT = _first_existing(
    "BLOOMBLOW_COMFY_DIR",
    os.path.join(_HERE, "ComfyUI"),
    os.path.join(_HERE, "..", "ComfyUI"),
    os.path.join(_HERE, "..", "ComfyUI_windows_portable", "ComfyUI"),
    os.path.join(_HERE, "..", "BloomBlow-Test", "ComfyUI"),
    r"C:\workspace\AI\BloomBlow-Test\ComfyUI",
)
SEED_ROOT = _first_existing(
    "BLOOMBLOW_SEED_ROOT",
    os.path.join(_HERE, "assets", "the-seed"),
    os.path.join(_HERE, "the-seed"),
    os.path.join(_HERE, "..", "the-seed"),
    os.path.join(_HERE, "..", "BloomBlow-Asset", "the-seed"),
    r"g:\내 드라이브\Work\BloomBlow-Asset\the-seed",
)
PROGRAM_LORA_DIR = os.environ.get("BLOOMBLOW_LORA_DIR", os.path.join(_HERE, "loras"))
COMFY_INPUT = os.environ.get("BLOOMBLOW_COMFY_INPUT", os.path.join(COMFY_ROOT, "input"))
COMFY_OUTPUT = os.environ.get("BLOOMBLOW_COMFY_OUTPUT", os.path.join(COMFY_ROOT, "output"))


def sync_program_loras(comfy_root: str = COMFY_ROOT) -> list[str]:
    """Ensure program-managed BloomBlow LoRAs are staged into ComfyUI/models/loras/bloomblow."""
    if not os.path.isdir(PROGRAM_LORA_DIR) or not os.path.isdir(comfy_root):
        return []
    dst_dir = os.path.join(comfy_root, "models", "loras", "bloomblow")
    os.makedirs(dst_dir, exist_ok=True)
    copied = []
    for fn in sorted(os.listdir(PROGRAM_LORA_DIR)):
        if not fn.lower().endswith(".safetensors"):
            continue
        src = os.path.join(PROGRAM_LORA_DIR, fn)
        dst = os.path.join(dst_dir, fn)
        if not os.path.isfile(dst) or os.path.getsize(dst) != os.path.getsize(src):
            shutil.copy2(src, dst)
            copied.append(fn)
    return copied

# Exact 12-color material mask IDs from BloomBlow the-seed *-material.png
HAIR_RGB = np.array([239, 63, 85], dtype=np.uint8)
HAIR_TIE_RGB = np.array([174, 78, 222], dtype=np.uint8)
SKIN_RGB = np.array([197, 145, 109], dtype=np.uint8)
EYE_RGB = np.array([126, 232, 57], dtype=np.uint8)
SHORTS_MAIN_RGB = np.array([62, 124, 244], dtype=np.uint8)
SHORTS_TRIM_RGB = np.array([44, 211, 221], dtype=np.uint8)
GLOVE_MAIN_RGB = np.array([155, 89, 238], dtype=np.uint8)
GLOVE_CUFF_RGB = np.array([242, 90, 184], dtype=np.uint8)
BRA_MAIN_RGB = np.array([77, 220, 113], dtype=np.uint8)
BRA_TRIM_RGB = np.array([14, 143, 92], dtype=np.uint8)
BOOT_MAIN_RGB = np.array([250, 215, 66], dtype=np.uint8)
BOOT_SOLE_RGB = np.array([241, 139, 40], dtype=np.uint8)


NO_BRA_KEYS = ("topless", "nude", "naked", "no bra", "bare chest")


def detect_topless(text: str) -> bool:
    """Return True when a character/outfit prompt requests a bare upper torso (`topless`)."""
    low = (text or "").lower()
    return any(k in low for k in NO_BRA_KEYS)


def normalize_hair_prompt(hair: str) -> str:
    """Expand non-Danbooru hair modifiers (e.g. 'silver ash') into standard tags for both illust and motion."""
    s = re.sub(r"\bsilver\s+ash(?:\s+hair)?\b,?\s*", "silver hair, grey hair, ", hair or "", flags=re.IGNORECASE)
    return re.sub(r",\s*,+", ",", s).strip(" ,")


def parse_args():
    p = argparse.ArgumentParser(description="Automated BloomBlow motion sprite pipeline via ComfyUI API.")
    p.add_argument("--style", default="short", help="Base the-seed hairstyle folder (e.g. short, bob, long)")
    p.add_argument("--frames", nargs="+", default=["idle-1", "straight-2"], help="Frames to generate, or 'all'")
    p.add_argument("--hair-prompt", default="silver hair, long hair, wavy hair, side-swept bangs")
    p.add_argument("--skirt", action="store_true", help="Also replace shorts with skirt in prompt/mask")
    p.add_argument("--topless", action="store_true", help="Replace sports bra with bare chest in prompt/mask")
    p.add_argument("--body-type", default="standard", choices=("standard", "slim", "slender"), help="Optional slender inward body transform (standard=0px, slim=2px, slender=4px)")
    p.add_argument("--skirt-prompt", default="teal pleated miniskirt, white waistband")
    p.add_argument("--match-outfit", action="store_true", help="Deterministically recolor bra/boots via material mask to match palette")
    p.add_argument("--eye-color", default="", help="Optional eye iris color name or #RRGGBB hex")
    p.add_argument("--cuff-color", default="", help="Optional glove cuff color name or #RRGGBB hex")
    p.add_argument("--glove-color", default="", help="Optional boxing glove main color name or #RRGGBB hex")
    p.add_argument("--boot-color", default="", help="Optional boxing boot main color name or #RRGGBB hex")
    p.add_argument("--shorts-color", default="", help="Optional boxing shorts main color name or #RRGGBB hex (defaults to --accent-color)")
    p.add_argument("--accent-color", default="", help="Optional outfit accent color name for prompt text")
    p.add_argument("--extra", default="", help="Optional extra props/accessories (e.g. black choker, bandage on cheek)")
    p.add_argument("--ref-image", default="", help="Optional reference character illustration for IP-Adapter color/style lock")
    p.add_argument("--ip-weight", type=float, default=0.45, help="IP-Adapter weight when --ref-image is set")
    p.add_argument("--lora", default=r"bloomblow\bloomblow_motion_animagine31_v1.safetensors")
    p.add_argument("--lora-strength", type=float, default=0.9)
    p.add_argument("--canny-strength", type=float, default=0.55)
    p.add_argument("--denoise", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sampler", default="euler")
    p.add_argument("--scheduler", default="normal")
    p.add_argument("--anchor-ref", default="", help="Optional motion anchor frame PNG (e.g. idle-1)")
    p.add_argument("--ip-combine", default="concat", choices=("concat", "norm average", "average"))
    p.add_argument("--out-dir", default=os.path.join(COMFY_OUTPUT, "BloomBlowAuto"))
    p.add_argument("--split-passes", action="store_true", help="Experimental 2-pass split: bald body/outfit pass first, cropped head/hair pass second")
    p.add_argument("--hair-back", default="", help="Modular back hair part under _hair_parts/ (e.g. back_wolf, back_bun)")
    p.add_argument("--hair-bangs", default="", help="Modular bangs part under _hair_parts/ (e.g. bangs_messy, bangs_blunt)")
    p.add_argument("--hair-part", default="", help="Legacy alias for --hair-back (separated main hair-part under _hair_parts/)")
    p.add_argument("--hair-sub", default="", help="Optional sub hair accessory pack (e.g. ahoge, headband) or legacy bangs pack")
    p.add_argument("--hair-autonomy", default="auto", choices=("auto", "fixed", "free"), help="Hair autonomy for _bald_base modular parts")
    p.add_argument("--skip-existing", action="store_true", help="Skip frames whose output PNG already exists")
    p.add_argument("--no-gif", action="store_true", help="Skip writing per-motion animated GIFs into _motion_gifs")
    return p.parse_args()


SKIRT_COLORS = {
    "teal": (12, 144, 158),
    "cyan": (12, 165, 190),
    "blue": (32, 108, 215),
    "navy": (28, 44, 96),
    "black": (28, 28, 30),
    "red": (185, 34, 42),
    "pink": (215, 105, 148),
    "purple": (135, 72, 195),
    "green": (38, 168, 86),
    "amber": (218, 148, 32),
    "gold": (218, 165, 42),
    "orange": (225, 122, 36),
    "brown": (128, 76, 48),
    "gray": (136, 142, 152),
    "silver": (200, 206, 218),
    "yellow": (228, 198, 48),
    "white": (238, 238, 240),
}

EXTRA_HAIR_COLORS = {
    **SKIRT_COLORS,
    "silver": (200, 206, 218),
    "grey": (136, 142, 152),
    "platinum": (228, 226, 214),
    "blonde": (234, 202, 118),
    "blond": (234, 202, 118),
    "brunette": (92, 58, 38),
    "auburn": (152, 62, 38),
    "chestnut": (136, 72, 44),
    "lavender": (176, 148, 224),
    "violet": (132, 76, 196),
    "magenta": (206, 66, 152),
    "crimson": (176, 28, 42),
    "scarlet": (204, 38, 42),
    "aqua": (48, 196, 210),
    "turquoise": (38, 186, 182),
    "emerald": (32, 164, 96),
    "mint": (118, 214, 174),
    "ash": (156, 154, 150),
    "dark": (34, 38, 46),
}


def first_color_name(text: str, extra: dict[str, tuple[int, int, int]] | None = None) -> str:
    """Return the earliest mentioned palette color name (word-boundary), so 'white ... with red trim' picks 'white'."""
    s = (text or "").lower()
    palette = extra or SKIRT_COLORS
    best_pos, best_name = len(s) + 1, ""
    for name in palette:
        m = re.search(rf"\b{re.escape(name)}\b", s)
        if m and m.start() < best_pos:
            best_pos, best_name = m.start(), name
    return best_name


CLOTH_COLOR_ALIASES = {
    **SKIRT_COLORS,
    "silver": (200, 206, 218),
    "grey": (136, 142, 152),
    "yellow": (228, 198, 48),
    "golden": (218, 165, 42),
    "hazel": (152, 112, 56),
    "magenta": (206, 66, 152),
    "crimson": (176, 28, 42),
    "scarlet": (204, 38, 42),
    "maroon": (128, 28, 42),
    "aqua": (48, 196, 210),
    "turquoise": (38, 186, 182),
    "emerald": (32, 164, 96),
    "mint": (118, 214, 174),
    "violet": (132, 76, 196),
}


def parse_color(val: str) -> tuple[int, int, int] | None:
    s = (val or "").strip().lower()
    if not s or s in ("keep", "orig", "original", "none"):
        return None
    if s.startswith("#") and len(s) == 7:
        return (int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16))
    cname = first_color_name(s, CLOTH_COLOR_ALIASES)
    return CLOTH_COLOR_ALIASES[cname] if cname else None


def pick_skirt_color(prompt: str) -> tuple[int, int, int]:
    return parse_color(prompt) or (42, 46, 54)


def recolor_part(
    img: np.ndarray,
    mask: np.ndarray,
    target_rgb: tuple[int, int, int],
    spec_strength: float | None = None,
) -> np.ndarray:
    """Recolor masked pixels while preserving satin specular sheen, shading contrast, and dark outlines."""
    if not np.any(mask):
        return img
    out = img.copy()
    rgb_f = out[:, :, :3].astype(np.float32) / 255.0
    lum = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]

    fab = mask & (lum > 0.10)
    if not np.any(fab):
        fab = mask
    p50 = max(0.08, float(np.percentile(lum[fab], 50)))
    p90 = max(p50 + 0.04, float(np.percentile(lum[fab], 90)))
    tgt = np.array(target_rgb, dtype=np.float32) / 255.0
    tgt_l = 0.299 * tgt[0] + 0.587 * tgt[1] + 0.114 * tgt[2]

    rel = lum / p50
    if tgt_l > 0.72 and p50 < 0.25:
        # Lift very dark sources (e.g. royal blue boots) only when mapping to bright white
        shade = np.clip(0.40 + 0.60 * rel, 0.20, 1.35)
    elif tgt_l < 0.35:
        shade = np.clip(rel ** 1.35, 0.18, 1.55)
    else:
        shade = np.clip(rel ** 1.15, 0.18, 1.45)

    new_rgb = np.clip(tgt[None, None, :] * shade[:, :, None], 0.0, 1.0)
    hi = np.clip((lum - (p50 + 0.25 * (p90 - p50))) / max(0.06, p90 - p50), 0.0, 1.0)
    if spec_strength is None:
        spec_strength = 0.42 if tgt_l < 0.35 else (0.55 if tgt_l < 0.72 else 0.75)
    spec = (hi ** 1.4) * spec_strength
    new_rgb = new_rgb * (1.0 - spec[:, :, None]) + spec[:, :, None]

    dark_w = np.clip((lum - 0.03) / 0.10, 0.0, 1.0)[:, :, None]
    gray = np.repeat(lum[:, :, None], 3, axis=2)
    new_rgb = gray * (1.0 - dark_w) + new_rgb * dark_w

    apply = mask & (out[:, :, 3] > 20) if out.shape[2] == 4 else mask
    out[apply, :3] = np.clip(new_rgb[apply] * 255.0, 0, 255).astype(np.uint8)
    return out


def _iris_mask(img: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """Select colored iris pixels (green/blue, incl. AA rim) while leaving sclera, lashes, hair, and warm skin untouched."""
    hair = match_colors(mat, [HAIR_RGB, HAIR_TIE_RGB])
    eye_box = (cv2.dilate(match_colors(mat, [EYE_RGB]).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (~hair)
    r, g, b = img[:, :, 0].astype(np.int16), img[:, :, 1].astype(np.int16), img[:, :, 2].astype(np.int16)
    is_green = (g >= r - 12) & (g >= b + 18) & (g >= 45)
    is_blue = (b >= r + 14) & (b >= 55) & ((b - g) >= -25)
    return eye_box & (is_green | is_blue)


def _pick_contrast_trim(main_rgb: tuple[int, int, int], accent_rgb: tuple[int, int, int] | None = None) -> tuple[int, int, int]:
    """Return a clean contrasting trim/sole color (using accent if distinct, else charcoal for white or white for dark)."""
    if accent_rgb is not None and max(abs(a - b) for a, b in zip(accent_rgb, main_rgb)) >= 45:
        return accent_rgb
    return (38, 42, 48) if min(main_rgb) >= 200 else (234, 238, 242)


def _infer_secondary_color(text: str, main_rgb: tuple[int, int, int] | None = None) -> tuple[int, int, int] | None:
    """Extract secondary accent/trim/lace color from text phrases like 'white skirt with black line'."""
    low = (text or "").lower()
    if " with " in low:
        tail = low.split(" with ", 1)[1]
        c = parse_color(tail)
        if c:
            return c
    for m in re.finditer(r"\b([a-z]+)\b", low):
        c = CLOTH_COLOR_ALIASES.get(m.group(1))
        if c and (main_rgb is None or max(abs(a - b) for a, b in zip(c, main_rgb)) >= 45):
            return c
    return None


def recolor_outfit(
    rgba: np.ndarray,
    mat: np.ndarray,
    accent_rgb: tuple[int, int, int],
    include_shorts: bool = False,
    eye_rgb: tuple[int, int, int] | None = None,
    cuff_rgb: tuple[int, int, int] | None = None,
    glove_rgb: tuple[int, int, int] | None = None,
    boot_rgb: tuple[int, int, int] | None = None,
    shorts_rgb: tuple[int, int, int] | None = None,
    trim_rgb: tuple[int, int, int] | None = None,
    sole_rgb: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """Sync bra, boots (and optionally shorts, trim, soles, iris, boxing gloves, glove cuffs) via material IDs."""
    out = recolor_part(rgba, match_colors(mat, [BRA_MAIN_RGB]), accent_rgb)
    out = recolor_part(out, match_colors(mat, [BRA_TRIM_RGB]), _pick_contrast_trim(accent_rgb, trim_rgb))
    boot_main = boot_rgb if boot_rgb is not None else (232, 236, 240)
    out = recolor_part(out, match_colors(mat, [BOOT_MAIN_RGB]), boot_main)
    eff_sole = sole_rgb if sole_rgb is not None else _pick_contrast_trim(boot_main, trim_rgb or accent_rgb)
    out = recolor_part(out, match_colors(mat, [BOOT_SOLE_RGB]), eff_sole)
    if include_shorts:
        eff_shorts = shorts_rgb if shorts_rgb is not None else accent_rgb
        out = recolor_part(out, match_colors(mat, [SHORTS_MAIN_RGB]), eff_shorts)
        eff_trim = trim_rgb if trim_rgb is not None else _pick_contrast_trim(eff_shorts, accent_rgb)
        out = recolor_part(out, match_colors(mat, [SHORTS_TRIM_RGB]), eff_trim)
    if glove_rgb is not None:
        out = recolor_part(out, match_colors(mat, [GLOVE_MAIN_RGB]), glove_rgb)
    eff_cuff = cuff_rgb if cuff_rgb is not None else (glove_rgb if glove_rgb is not None else (232, 236, 240))
    out = recolor_part(out, match_colors(mat, [GLOVE_CUFF_RGB]), eff_cuff)
    if eye_rgb is not None:
        out = recolor_part(out, _iris_mask(out, mat), eye_rgb)
    return out


def resolve_outfit_colors(args) -> dict:
    """Resolve explicit and reference-inferred palette RGBs (incl. secondary trim/sole) for motion prep."""
    ref_parts: dict = {}
    ref_path = getattr(args, "ref_image", "") or ""
    if ref_path and os.path.isfile(ref_path + ".json"):
        try:
            with open(ref_path + ".json", encoding="utf-8") as rjf:
                ref_parts = (json.load(rjf).get("custom_parts") or {})
        except Exception:
            ref_parts = {}

    if getattr(args, "skirt", False) and not (getattr(args, "skirt_prompt", "") or "").strip():
        if ref_parts.get("bottom"):
            args.skirt_prompt = str(ref_parts["bottom"]).strip()
    if not (getattr(args, "extra", "") or "").strip() and ref_parts.get("extra"):
        args.extra = str(ref_parts["extra"]).strip()

    accent_color = (getattr(args, "accent_color", "") or "").strip()
    skirt_prompt = (getattr(args, "skirt_prompt", "") or "").strip()
    skirt_head = re.split(r"\bwith\b", skirt_prompt.lower(), maxsplit=1)[0]
    skirt_col_txt = pick_skirt_color(skirt_head) if (getattr(args, "skirt", False) and skirt_head) else None
    # Keep skirt_rgb as bra/accent palette (`recolor_outfit` param 3 colors BRA_MAIN_RGB), while shorts_rgb carries skirt color
    skirt_rgb = parse_color(accent_color) or skirt_col_txt or pick_skirt_color(skirt_prompt)
    eye_rgb = parse_color(getattr(args, "eye_color", ""))
    cuff_rgb = parse_color(getattr(args, "cuff_color", ""))
    glove_rgb = parse_color(getattr(args, "glove_color", ""))
    boot_rgb = parse_color(getattr(args, "boot_color", ""))
    shorts_rgb = parse_color(getattr(args, "shorts_color", ""))
    if shorts_rgb is None and getattr(args, "skirt", False):
        shorts_rgb = skirt_col_txt or pick_skirt_color(skirt_prompt)

    bottom_txt = (skirt_prompt if getattr(args, "skirt", False) else "") or str(ref_parts.get("bottom") or "")
    trim_rgb = _infer_secondary_color(bottom_txt, shorts_rgb or skirt_rgb) or _infer_secondary_color(str(ref_parts.get("top") or ""), skirt_rgb)

    boots_txt = str(ref_parts.get("boots") or "")
    eff_boot_main = boot_rgb if boot_rgb is not None else (232, 236, 240)
    sole_rgb = _infer_secondary_color(boots_txt, eff_boot_main)

    if cuff_rgb is None and ref_parts.get("gloves") and "cuff" in str(ref_parts["gloves"]).lower():
        cuff_rgb = _infer_secondary_color(str(ref_parts["gloves"]), glove_rgb)

    return {
        "skirt_rgb": skirt_rgb,
        "eye_rgb": eye_rgb,
        "cuff_rgb": cuff_rgb,
        "glove_rgb": glove_rgb,
        "boot_rgb": boot_rgb,
        "shorts_rgb": shorts_rgb,
        "trim_rgb": trim_rgb,
        "sole_rgb": sole_rgb,
    }


def match_colors(mat: np.ndarray, colors: list[np.ndarray]) -> np.ndarray:
    mask = np.zeros(mat.shape[:2], dtype=bool)
    for c in colors:
        mask |= np.all(mat == c, axis=-1)
    return mask


def _filter_min_area(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Drop tiny stray anti-aliased material mask specks smaller than `min_area` pixels."""
    if min_area <= 1 or not np.any(mask):
        return mask
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = np.zeros_like(mask)
    for cid in range(1, n):
        if int(st[cid, cv2.CC_STAT_AREA]) >= min_area:
            out |= (lbl == cid)
    return out


def build_face_hair_masks(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Return (hair_raw, hair_zone, eye_protect, has_open_eye) strictly anchored to material masks."""
    scale = mat.shape[0] / 1254.0
    hair_raw = match_colors(mat, [HAIR_RGB, HAIR_TIE_RGB])
    eye_raw = match_colors(mat, [EYE_RGB])
    min_eye_area = max(6, int(round(20 * scale * scale)))
    if np.any(eye_raw):
        n_el, e_lbl, e_stats, _ = cv2.connectedComponentsWithStats(eye_raw.astype(np.uint8))
        keep_e = np.zeros_like(eye_raw)
        for ei in range(1, n_el):
            if e_stats[ei, cv2.CC_STAT_AREA] >= min_eye_area:
                keep_e |= (e_lbl == ei)
        eye_raw = keep_e

    skin_raw = match_colors(mat, [SKIN_RGB])
    gloves_raw = match_colors(mat, [GLOVE_MAIN_RGB, GLOVE_CUFF_RGB])
    if np.any(eye_raw):
        # Open-eye frames: never expand into forehead skin/eyebrows/eyes
        eye_protect = (skin_raw | (cv2.dilate(eye_raw.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)) & (~hair_raw) & (~gloves_raw)
        hair_zone = (cv2.dilate(hair_raw.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (~skin_raw) & (~eye_raw)
    else:
        # No-open-eye frames: close only tiny <13px bang pinch crevices (lose-3) while keeping cheeks/mouth/lashes intact
        k_pinch = max(9, int(round(13 * scale)) | 1)
        hair_pinch = cv2.morphologyEx(hair_raw.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_pinch, k_pinch))) > 0
        eye_protect = skin_raw & (~hair_pinch) & (~gloves_raw)
        hair_zone = (cv2.dilate(hair_pinch.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (~eye_protect)
    return hair_raw, hair_zone, eye_protect, bool(np.any(eye_raw))


MULTI_HAIR_KEYS = (
    "multicolor", "rainbow", "two-tone", "two tone", "gradient", "ombre",
    "colored inner", "inner hair", "streaked", "hair streak", "streaks", "streak", "highlight",
)
FOREHEAD_OPEN_KEYS = (
    "no bangs", "forehead", "parted bangs", "center part",
    "swept back", "slicked back", "hair pulled back",
)
_FOREHEAD_META_CACHE: dict | None = None
_FOREHEAD_ANC_KEYS = ("high_L", "high_R", "mid_L", "mid_R", "low_L", "low_R")


def is_forehead_open(hair_prompt: str) -> bool:
    """Return True when hair_prompt requests an exposed/parted forehead without heavy front bangs."""
    hp = (hair_prompt or "").lower()
    return any(k in hp for k in FOREHEAD_OPEN_KEYS)


def _load_forehead_meta() -> dict | None:
    global _FOREHEAD_META_CACHE
    if _FOREHEAD_META_CACHE is None:
        meta_p = os.path.join(SEED_ROOT, "_forehead_base", "meta.json")
        if os.path.isfile(meta_p):
            with open(meta_p, "r", encoding="utf-8") as f:
                _FOREHEAD_META_CACHE = json.load(f)
    return _FOREHEAD_META_CACHE


def apply_forehead_base(
    orig_1254: np.ndarray,
    mat_1254: np.ndarray,
    style: str,
    frame: str,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Composite pre-baked bare forehead + eyebrows onto any seed style for forehead_open prompts."""
    fb_dir = os.path.join(SEED_ROOT, "_forehead_base")
    fb_r_p = os.path.join(fb_dir, f"{frame}.png")
    fb_m_p = os.path.join(fb_dir, f"{frame}-material.png")
    meta = _load_forehead_meta()
    if not (meta and os.path.isfile(fb_r_p) and os.path.isfile(fb_m_p)):
        return orig_1254, mat_1254, False
    if meta.get("is_bald"):
        return orig_1254, mat_1254, False
    fr_info = meta.get("frames", {}).get(frame)
    src_style = (meta.get("source_style") or "short").strip()
    vs_m_p = os.path.join(SEED_ROOT, src_style, f"seed-{src_style}-{frame}-material.png")
    if not fr_info or not os.path.isfile(vs_m_p):
        return orig_1254, mat_1254, False

    h, w = orig_1254.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in fr_info["box"]]
    with Image.open(fb_r_p) as im_fr, Image.open(fb_m_p) as im_fm, Image.open(vs_m_p) as im_vm:
        fb_crop_r = np.asarray(im_fr.convert("RGBA"))
        fb_crop_m = np.asarray(im_fm.convert("RGB"))
        vs_m_full = np.asarray(im_vm.convert("RGB").resize((w, h), Image.Resampling.NEAREST))

    fb_r = np.zeros_like(orig_1254)
    fb_m = np.zeros_like(mat_1254)
    fb_r[y0:y1, x0:x1] = fb_crop_r
    fb_m[y0:y1, x0:x1] = fb_crop_m
    fb_raw_skin = match_colors(fb_m, [SKIN_RGB]) & (fb_r[:, :, 3] > 60)
    vs_hair_full = match_colors(vs_m_full, [HAIR_RGB, HAIR_TIE_RGB])
    vs_anc, _ = load_or_init_anchors(src_style)
    u_shift = 0.0
    if meta.get("is_bald") and vs_anc.get("frames", {}).get(frame):
        va_cap = vs_anc["frames"][frame]
        hm_c = 0.5 * (np.array(va_cap["high_L"], np.float32) + np.array(va_cap["high_R"], np.float32))
        lm_c = 0.5 * (np.array(va_cap["low_L"], np.float32) + np.array(va_cap["low_R"], np.float32))
        vv_c = lm_c - hm_c
        vn_c = max(1e-4, float(np.linalg.norm(vv_c)))
        u_up_c = -(vv_c / vn_c)
        u_rt_c = np.array([-u_up_c[1], u_up_c[0]], dtype=np.float32)
        yy_c, xx_c = np.mgrid[0:h, 0:w].astype(np.float32)
        face_right = bool(fr_info.get("face_right", frame not in ("hit_hook_big-2", "hit_hook_small-2")))
        f_sgn = (1.0 if u_rt_c[0] >= 0.0 else -1.0) * (1.0 if face_right else -1.0)
        du_raw = (xx_c - lm_c[0]) * u_up_c[0] + (yy_c - lm_c[1]) * u_up_c[1]
        df_raw = ((xx_c - lm_c[0]) * u_rt_c[0] + (yy_c - lm_c[1]) * u_rt_c[1]) * f_sgn
        hc_c = 0.5 * (hm_c + lm_c)
        skull_m = fb_raw_skin & (((xx_c - hc_c[0]) ** 2 + (yy_c - hc_c[1]) ** 2) <= 115.0 ** 2)
        if int(skull_m.sum()) >= 200:
            u_top = float(np.percentile(du_raw[skull_m], 99))
            sk_u = skull_m & (du_raw >= u_top - 65.0)
            if int(sk_u.sum()) >= 50:
                f_front = float(np.percentile(df_raw[sk_u], 99))
                f_back = float(np.percentile(df_raw[sk_u], 1))
                f_mid = 0.5 * (f_front + f_back)
                r_head = float(np.clip(0.5 * (f_front - f_back), 60.0, 90.0))
            else:
                f_mid, r_head = -15.0, 76.0
        else:
            u_top, f_mid, r_head = 115.0, -15.0, 76.0
        u_c = u_top - r_head
        lm_yu = (0.0 - u_c) / r_head
        u_shift = float(np.clip(lm_yu + 0.20, 0.0, 0.22))
        xf = (df_raw - f_mid) / r_head
        yu = (du_raw - u_c) / r_head
        r_sk = np.hypot(xf, yu)
        th_sk = np.degrees(np.arctan2(yu, xf))
        yu_ref = -0.04 + u_shift
        du_floor = -6.0 if u_shift > 0.15 else -26.0
        dx_f = np.minimum(xf - 0.85, 0.0)
        dy_top = np.maximum(yu - yu_ref, 0.0)
        dy_bot = np.maximum(yu_ref - yu, 0.0)
        fh_top = (yu >= yu_ref) & (((dx_f / 0.58) ** 2 + (dy_top / 0.58) ** 2) <= 1.0)
        fh_bot = (yu < yu_ref) & (((dx_f / 0.64) ** 2 + (dy_bot / 0.78) ** 2) <= 1.0)
        fh_cap = (fh_top | fh_bot) & (r_sk <= 1.08) & (du_raw >= du_floor)
        fb_dome = fb_raw_skin & fh_cap
        fb_dome |= (cv2.dilate(fb_dome.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (fb_r[:, :, 3] > 60) & (fb_m.sum(axis=-1) == 0) & fh_cap
        th_join = 34.0 + u_shift * 30.0
        t_ang = np.clip((th_sk - th_join) / 28.0, 0.0, 1.0)
        r_allow = 1.00 + 0.38 * (t_ang ** 1.4)
        sky_bot_ok = (yu >= -0.45 + u_shift) | ((yu >= -0.75 + u_shift) & (r_sk <= 1.22) & (xf >= 0.62))
        sky_wedge = sky_bot_ok & (du_raw >= du_floor) & (xf >= 0.40) & (r_sk <= 1.95) & (
            (th_sk <= th_join) | ((th_sk < th_join + 28.0) & (r_sk > r_allow))
        )
        fb_sky_zone = np.zeros((h, w), dtype=bool)
        fb_sky_zone[y0:y1, x0:x1] = (fb_crop_r[:, :, 3] < 40) & sky_wedge[y0:y1, x0:x1]
    else:
        exposed_only = fb_raw_skin & vs_hair_full
        fb_dome = (
            (cv2.morphologyEx(exposed_only.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)) > 0)
            | (cv2.dilate(exposed_only.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0)
        ) & fb_raw_skin
        fb_sky_zone = np.zeros((h, w), dtype=bool)
        fb_sky_zone[y0:y1, x0:x1] = (fb_crop_r[:, :, 3] < 40) & (cv2.dilate(fb_dome[y0:y1, x0:x1].astype(np.uint8), np.ones((21, 21), np.uint8)) > 0)

    identical_face = style == src_style
    if not identical_face:
        st_anc, _ = load_or_init_anchors(style)
        va = vs_anc.get("frames", {}).get(frame)
        sa = st_anc.get("frames", {}).get(frame)
        if va and sa:
            hm_v = 0.5 * (np.array(va["high_L"]) + np.array(va["high_R"]))
            lm_v = 0.5 * (np.array(va["low_L"]) + np.array(va["low_R"]))
            hm_s = 0.5 * (np.array(sa["high_L"]) + np.array(sa["high_R"]))
            lm_s = 0.5 * (np.array(sa["low_L"]) + np.array(sa["low_R"]))
            vv, vs = lm_v - hm_v, lm_s - hm_s
            sc = float(np.clip(np.linalg.norm(vs) / max(1e-4, np.linalg.norm(vv)), 0.94, 1.06))
            ang = float(np.clip(np.degrees(np.arctan2(vs[1], vs[0]) - np.arctan2(vv[1], vv[0])), -4.0, 4.0))
            M = cv2.getRotationMatrix2D((float(lm_v[0]), float(lm_v[1])), -ang, sc)
            M[0, 2] += float(lm_s[0] - lm_v[0])
            M[1, 2] += float(lm_s[1] - lm_v[1])
            eye_v = match_colors(vs_m_full, [EYE_RGB])
            eye_s_m = match_colors(mat_1254, [EYE_RGB])
            if np.any(eye_v) and np.any(eye_s_m):
                ey_v, ex_v = np.where(eye_v)
                ey_s, ex_s = np.where(eye_s_m)
                v_pt = (M @ np.array([ex_v.mean(), ey_v.mean(), 1.0])).astype(np.float32)
                M[0, 2] += float(ex_s.mean() - v_pt[0])
                M[1, 2] += float(ey_s.mean() - v_pt[1])
            else:
                vs_r_p = os.path.join(SEED_ROOT, src_style, f"seed-{src_style}-{frame}.png")
                if os.path.isfile(vs_r_p):
                    with Image.open(vs_r_p) as im_vsr:
                        vs_r_full = np.asarray(im_vsr.convert("RGBA").resize((w, h), Image.Resampling.NEAREST))
                    yy_s, xx_s = np.mgrid[0:h, 0:w].astype(np.float32)
                    face_win = (((xx_s - lm_s[0]) ** 2 + (yy_s - lm_s[1]) ** 2) <= 130.0 ** 2)
                    sk_s = match_colors(mat_1254, [SKIN_RGB]) & face_win
                    vs_g = cv2.cvtColor(vs_r_full[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
                    st_g = cv2.cvtColor(orig_1254[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
                    vs_w = cv2.warpAffine(vs_g, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=1.0)
                    bx0, bx1 = max(0, int(lm_s[0] - 140)), min(w, int(lm_s[0] + 140))
                    by0, by1 = max(0, int(lm_s[1] - 140)), min(h, int(lm_s[1] + 140))
                    fit_m = np.where(sk_s[by0:by1, bx0:bx1], 255, 0).astype(np.uint8)
                    if int(fit_m.sum()) > 100:
                        try:
                            w_tr = np.eye(2, 3, dtype=np.float32)
                            _, w_tr = cv2.findTransformECC(
                                st_g[by0:by1, bx0:bx1], vs_w[by0:by1, bx0:bx1], w_tr,
                                cv2.MOTION_TRANSLATION, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-4), fit_m,
                            )
                            M[0, 2] -= float(np.clip(w_tr[0, 2], -18.0, 18.0))
                            M[1, 2] -= float(np.clip(w_tr[1, 2], -18.0, 18.0))
                        except Exception:
                            sk_v95 = match_colors(vs_m_full, [SKIN_RGB]) & (((xx_s - lm_v[0]) ** 2 + (yy_s - lm_v[1]) ** 2) <= 95.0 ** 2)
                            sk_s95 = match_colors(mat_1254, [SKIN_RGB]) & (((xx_s - lm_s[0]) ** 2 + (yy_s - lm_s[1]) ** 2) <= 95.0 ** 2)
                            if np.any(sk_v95) and np.any(sk_s95):
                                dv_c = np.array([xx_s[sk_v95].mean(), yy_s[sk_v95].mean()]) - lm_v
                                ds_c = np.array([xx_s[sk_s95].mean(), yy_s[sk_s95].mean()]) - lm_s
                                M[0, 2] += float(np.clip(ds_c[0] - dv_c[0], -14.0, 14.0))
                                M[1, 2] += float(np.clip(ds_c[1] - dv_c[1], -14.0, 14.0))
            yy_s, xx_s = np.mgrid[0:h, 0:w].astype(np.float32)
            vn_s = max(1e-4, float(np.linalg.norm(vs)))
            sc_head = vn_s / 64.0
            u_up_s = -(vs / vn_s)
            u_rt_s = np.array([-u_up_s[1], u_up_s[0]], dtype=np.float32)
            du_s = (xx_s - lm_s[0]) * u_up_s[0] + (yy_s - lm_s[1]) * u_up_s[1]
            ds_s = (xx_s - lm_s[0]) * u_rt_s[0] + (yy_s - lm_s[1]) * u_rt_s[1]
            # Strictly bound cross-style swap to upper forehead+brows dome between temples (never bite ears or sidelocks)
            dome_roi_s = (du_s >= (-6.0 if u_shift > 0.15 else -32.0) * sc_head) if meta.get("is_bald") else ((du_s >= -2.0 * sc_head) & (np.abs(ds_s) <= 56.0 * sc_head))
            fb_r = cv2.warpAffine(fb_r, M, (w, h), flags=cv2.INTER_LANCZOS4, borderValue=(0, 0, 0, 0))
            fb_m = cv2.warpAffine(fb_m, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=(0, 0, 0))
            fb_dome = (cv2.warpAffine(fb_dome.astype(np.uint8) * 255, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) > 127) & dome_roi_s
            fb_sky_zone = (cv2.warpAffine(fb_sky_zone.astype(np.uint8) * 255, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) > 127) & dome_roi_s

    fb_skin = fb_dome & (fb_r[:, :, 3] > 60)
    eye_s = cv2.dilate(match_colors(mat_1254, [EYE_RGB]).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    body_prot = match_colors(mat_1254, [
        GLOVE_MAIN_RGB, GLOVE_CUFF_RGB, BRA_MAIN_RGB, BRA_TRIM_RGB,
        SHORTS_MAIN_RGB, SHORTS_TRIM_RGB, BOOT_MAIN_RGB, BOOT_SOLE_RGB,
    ])
    st_hair = match_colors(mat_1254, [HAIR_RGB, HAIR_TIE_RGB])
    st_blue = (
        (orig_1254[:, :, 3] > 60) & (~eye_s)
        & ((orig_1254[:, :, 2].astype(np.int16) - orig_1254[:, :, 0].astype(np.int16)) >= 30)
        & ((orig_1254[:, :, 2].astype(np.int16) - orig_1254[:, :, 1].astype(np.int16)) >= 20)
    )
    st_hair_all = st_hair | st_blue
    if identical_face:
        if meta.get("is_bald"):
            swap = fb_skin & (~eye_s) & (~body_prot)
        else:
            hair_rim = np.any(fb_m != vs_m_full, axis=-1) & (fb_r[:, :, 3] > 60)
            swap = (fb_skin | hair_rim) & (~eye_s) & (~body_prot)
    else:
        st_hair_exp = cv2.morphologyEx(st_hair_all.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) > 0
        swap = fb_skin & (st_hair_exp | (cv2.dilate(st_hair_all.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)) & (~eye_s) & (~body_prot)
    st_skin_orig = match_colors(mat_1254, [SKIN_RGB])
    clear_sky_bangs = fb_sky_zone & (orig_1254[:, :, 3] > 0) & (~st_skin_orig) & (~fb_dome) & (~eye_s) & (~body_prot)

    out_r = orig_1254.copy()
    out_m = mat_1254.copy()
    fb_src = fb_r
    if (not identical_face) and np.any(swap):
        st_skin_m = match_colors(mat_1254, [SKIN_RGB]) & (orig_1254[:, :, 3] > 128) & (~fb_skin)
        if np.any(st_skin_m):
            delta = np.clip(np.median(orig_1254[st_skin_m, :3], axis=0) - np.median(fb_r[swap, :3], axis=0), -18, 18)
            fb_adj = fb_r.copy()
            sk_body = swap & (fb_r[:, :, :3].mean(axis=-1) >= 120)
            fb_adj[sk_body, :3] = np.clip(fb_r[sk_body, :3].astype(np.float32) + delta * 0.65, 0, 255).astype(np.uint8)
            fb_src = fb_adj
    out_r[swap] = fb_src[swap]
    out_m[swap] = fb_m[swap]
    out_r[clear_sky_bangs] = 0
    out_m[clear_sky_bangs] = (0, 0, 0)
    return out_r, out_m, True


def _extract_tie_color(hair_prompt: str) -> str:
    """Return explicit ribbon/tie/headband color name from hair prompt (e.g. 'white' from 'white headband')."""
    hp = (hair_prompt or "").lower()
    m = re.search(r"\b([a-z]+)\s+(?:hair\s+)?(?:ribbons?|bows?|hairbands?|headbands?|circlets?|tiaras?|hair\s+ties?|ties?)\b", hp)
    if not m:
        return ""
    col = "gold" if m.group(1) == "golden" else m.group(1)
    return col if col in CLOTH_COLOR_ALIASES else ""


def _infer_hair_rgb(hair_prompt: str) -> tuple[int, int, int] | None:
    hp = (hair_prompt or "").lower()
    if any(k in hp for k in ("multicolor", "rainbow")):
        return None
    # Prefer the color word attached directly to 'hair' (e.g. 'black hair'), else earliest extended color
    m = re.search(r"\b([a-z]+)\s+hair\b", hp)
    if m and m.group(1) in EXTRA_HAIR_COLORS:
        return EXTRA_HAIR_COLORS[m.group(1)]
    cname = first_color_name(hp, EXTRA_HAIR_COLORS)
    return EXTRA_HAIR_COLORS[cname] if cname else None


BODY_SLIM_PX = {"standard": 0, "slim": 2, "slender": 4}


def resolve_slim_px(body_type: str | int = "standard") -> int:
    if isinstance(body_type, int):
        return max(0, min(6, body_type))
    return BODY_SLIM_PX.get(str(body_type or "standard").strip().lower(), 0)


def apply_slender_body(rgba: np.ndarray, mat: np.ndarray, slim_px: int) -> tuple[np.ndarray, np.ndarray]:
    """Pull torso/limb contours inward via distance-gradient remap, keeping head, gloves, boots, and dark ink crisp."""
    px = max(0, min(6, int(slim_px)))
    if px <= 0:
        return rgba, mat
    h, w = rgba.shape[:2]
    alpha = (rgba[:, :, 3] > 20).astype(np.uint8)
    hair_eye = match_colors(mat, [HAIR_RGB, HAIR_TIE_RGB, EYE_RGB])
    head_zone = cv2.dilate(hair_eye.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (95, 95))) > 0
    glv_boot = match_colors(mat, [GLOVE_MAIN_RGB, GLOVE_CUFF_RGB, BOOT_MAIN_RGB, BOOT_SOLE_RGB])
    glv_boot = cv2.dilate(glv_boot.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    slim_weight = (alpha > 0) & (~head_zone) & (~glv_boot)

    dist = cv2.distanceTransform(alpha, cv2.DIST_L2, 5)
    gy, gx = np.gradient(cv2.GaussianBlur(dist, (15, 15), 0))
    mag = np.hypot(gx, gy)
    nx = np.where(mag > 1e-4, gx / np.maximum(mag, 1e-4), 0.0)
    ny = np.where(mag > 1e-4, gy / np.maximum(mag, 1e-4), 0.0)

    w_edge = np.exp(-np.maximum(0.0, dist - px) / 14.0) * slim_weight.astype(np.float32)
    w_edge = cv2.GaussianBlur(w_edge, (21, 21), 0)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = (xx - (px * w_edge * nx)).astype(np.float32)
    map_y = (yy - (px * w_edge * ny)).astype(np.float32)

    warped_rgba = cv2.remap(rgba, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    warped_mat = cv2.remap(mat, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px * 2 + 1, px * 2 + 1))
    slim_alpha = (alpha > 0) & ((~slim_weight) | (cv2.erode(alpha, k) > 0))
    warped_rgba[~slim_alpha] = 0
    warped_mat[~slim_alpha] = 0
    return warped_rgba, warped_mat


def _compute_head_hair_frame(
    mat_work: np.ndarray,
    hair_raw: np.ndarray,
    skin_raw: np.ndarray,
    rgba_work: np.ndarray | None = None,
    bra_raw: np.ndarray | None = None,
) -> dict | None:
    """Compute head-oriented skull center, crown projection, and up/front unit axes even on tilted/fallen poses."""
    if not np.any(hair_raw) or not np.any(skin_raw):
        return None
    sc_k = mat_work.shape[0] / 1024.0
    def _k_odd(v: int) -> int:
        return max(3, int(round(v * sc_k)) | 1)

    eye_raw = match_colors(mat_work, [EYE_RGB])
    if np.any(eye_raw):
        face_anchor = eye_raw
    else:
        # Locate closed eyes/brows/mouth ink surrounded by face skin instead of grabbing shoulder/chest skin
        skin_close = cv2.morphologyEx(skin_raw.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((_k_odd(15), _k_odd(15)), np.uint8)) > 0
        near_hair = cv2.dilate(hair_raw.astype(np.uint8), np.ones((_k_odd(45), _k_odd(45)), np.uint8)) > 0
        opaque_fg = (rgba_work[:, :, 3] > 128) if rgba_work is not None else np.ones_like(skin_raw)
        ink_in_skin = _filter_min_area(skin_close & (~skin_raw) & (~hair_raw) & near_hair & opaque_fg, 4)
        face_anchor = ink_in_skin if np.any(ink_in_skin) else (near_hair & skin_raw)
    if not np.any(face_anchor):
        return None
    fy, fx = np.where(face_anchor)
    fc = np.array([float(fx.mean()), float(fy.mean())], dtype=np.float32)

    sy, sx = np.where(skin_raw)
    spts = np.column_stack([sx.astype(np.float32), sy.astype(np.float32)])
    fskin_pts = spts[np.linalg.norm(spts - fc, axis=1) <= 50.0 * sc_k]
    fskin = fskin_pts.mean(axis=0) if len(fskin_pts) else fc

    hy, hx = np.where(hair_raw)
    pts = np.column_stack([hx.astype(np.float32), hy.astype(np.float32)])
    # Core skull hair close to face center (excludes distant whipped tails like hit_hook_big-2)
    skull = pts[np.linalg.norm(pts - fskin, axis=1) <= 65.0 * sc_k]
    if len(skull) < 20:
        skull = pts[np.linalg.norm(pts - fc, axis=1) <= 95.0 * sc_k]
    if len(skull) < 20:
        return None
    sc = skull.mean(axis=0)
    u_up = sc - fskin
    n_up = float(np.linalg.norm(u_up))
    if n_up < 1e-4:
        u_up = np.array([0.0, -1.0], dtype=np.float32)
    else:
        u_up = (u_up / n_up).astype(np.float32)

    # Guard against whipped back hair pulling u_up sideways/downward relative to neck->head axis
    if bra_raw is not None and np.any(bra_raw):
        by, bx = np.where(bra_raw)
        bc = np.array([float(bx.mean()), float(by.mean())], dtype=np.float32)
        t_up = fskin - bc
        nt = float(np.linalg.norm(t_up))
        if nt > 1e-4:
            t_up /= nt
            if float(np.dot(u_up, t_up)) < 0.45:
                blend = u_up + 1.5 * t_up
                nb = float(np.linalg.norm(blend))
                if nb > 1e-4:
                    u_up = (blend / nb).astype(np.float32)

    # Orient u_side deterministically toward camera-facing right/up side (avoids collinear jitter flips)
    u_side = np.array([-u_up[1], u_up[0]], dtype=np.float32)
    if abs(float(u_side[0])) >= 0.25:
        if float(u_side[0]) < 0.0:
            u_side = -u_side
    elif float(u_side[1]) > 0.0:
        u_side = -u_side

    # Sample full skull dome above fskin along center band so crown_d lands at true top-of-head (~85..134px * sc_k)
    near_dome = pts[np.linalg.norm(pts - fskin, axis=1) <= 175.0 * sc_k]
    up_d = (near_dome - sc) @ u_up
    side_d = (near_dome - sc) @ u_side
    crown_band = up_d[(np.abs(side_d) <= 36.0 * sc_k) & (up_d >= 25.0 * sc_k) & (up_d <= 155.0 * sc_k)]
    if len(crown_band) >= 20:
        crown_d = float(np.clip(np.percentile(crown_band, 96), 85.0 * sc_k, 134.0 * sc_k))
    else:
        crown_d = float(np.clip(np.percentile((skull - sc) @ u_up, 96), 85.0 * sc_k, 134.0 * sc_k))
    crown_c = (sc + (0.48 * crown_d) * u_up).astype(np.float32)
    wide_skull = pts[np.linalg.norm(pts - crown_c, axis=1) <= 140.0 * sc_k]
    max_seed_up = float(np.percentile((wide_skull - sc) @ u_up, 99.5)) if len(wide_skull) else crown_d
    return {
        "sc": sc,
        "crown_c": crown_c,
        "u_up": u_up,
        "u_side": u_side,
        "crown_d": crown_d,
        "max_seed_up": max_seed_up,
    }


def _ellipse_mask(shape: tuple[int, int], center: np.ndarray, u_axis: np.ndarray, v_axis: np.ndarray, r_u: float, r_v: float) -> np.ndarray:
    """Return boolean mask of a rotated ellipse defined in (u_axis, v_axis) coordinates."""
    h, w = shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = xs - float(center[0])
    dy = ys - float(center[1])
    pu = dx * float(u_axis[0]) + dy * float(u_axis[1])
    pv = dx * float(v_axis[0]) + dy * float(v_axis[1])
    return ((pu / max(1.0, r_u)) ** 2 + (pv / max(1.0, r_v)) ** 2) <= 1.0


def _compute_waistband_mask(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (trim_waistband_mask, full_waistband_halfplane) oriented along the shorts->bra torso axis."""
    sm = match_colors(mat, [SHORTS_MAIN_RGB])
    st = match_colors(mat, [SHORTS_TRIM_RGB])
    if not np.any(sm) or not np.any(st):
        z = np.zeros(mat.shape[:2], dtype=bool)
        return z, z
    sh = sm | st
    br = match_colors(mat, [BRA_MAIN_RGB, BRA_TRIM_RGB])
    ys_sh, xs_sh = np.where(sh)
    c_sh = np.array([float(xs_sh.mean()), float(ys_sh.mean())], dtype=np.float32)
    if np.any(br):
        ys_br, xs_br = np.where(br)
        u = np.array([float(xs_br.mean()) - c_sh[0], float(ys_br.mean()) - c_sh[1]], dtype=np.float32)
        n = float(np.linalg.norm(u))
        u = (u / n) if n > 1e-3 else np.array([0.0, -1.0], dtype=np.float32)
    else:
        u = np.array([0.0, -1.0], dtype=np.float32)
    ys_m, xs_m = np.where(sm)
    cut = float(np.percentile((xs_m - c_sh[0]) * u[0] + (ys_m - c_sh[1]) * u[1], 97))
    h, w = mat.shape[:2]
    ys_g, xs_g = np.mgrid[0:h, 0:w].astype(np.float32)
    proj = (xs_g - c_sh[0]) * u[0] + (ys_g - c_sh[1]) * u[1]
    return (st & (proj >= cut - 2.0)), (proj >= cut - 5.0)


def _has_textured_hair_prompt(hp: str) -> bool:
    """Return True when the prompt asks for wavy/curly/fluffy silhouette changes that differ from straight seeds."""
    return any(k in hp for k in ("wavy", "wave", "curly", "curl", "fluffy", "messy", "ringlets", "spiral"))


def _is_one_side_up_prompt(hp: str) -> bool:
    """Return True when hair prompt asks for a single-sided tied-up style (`one-side up`, `left/right-side up`)."""
    low = (hp or "").lower()
    if any(k in low for k in ("twintail", "twin tail", "two-side up", "two side up", "half twin", "half-twin", "half up", "half-up", "pigtail")):
        return False
    return any(k in low for k in ("one-side up", "one side up", "left-side up", "left side up", "right-side up", "right side up"))


def _resolve_one_side_sign(hp: str) -> float:
    """Return -1.0 (viewer-left/back, default) or +1.0 (viewer-right/front) from directional prompt cues."""
    low = (hp or "").lower()
    if re.search(
        r"\b(?:right[- ]side(?:\s+up)?|right[- ]one[- ]side|(?:tied\s+|pinned\s+)?on\s+(?:the\s+)?right(?:\s+side)?)\b"
        r"|\bone[- ]side\s+up\b[^,;]*\bright\b|\(\s*right\s*\)|(?:^|,)\s*right\s*(?:,|$)",
        low,
    ):
        return 1.0
    return -1.0


def _seed_style_matches_hair(style: str, hair_prompt: str) -> bool:
    """Return True when the chosen seed style already animates the target hair silhouette."""
    st = (style or "").strip().lower()
    hp = (hair_prompt or "").strip().lower()
    tied_presets = ("half_up", "high_pony", "low_pony", "side_pony", "short_twin", "braid", "bun")
    if _has_textured_hair_prompt(hp) or _is_one_side_up_prompt(hp) or any(
        k in hp
        for k in (
            "hime",
            "drill",
            "two-side up",
            "two side up",
            "half twin",
            "half-twin",
            "half up",
            "half-up",
        )
    ) or (st not in tied_presets and "blunt" in hp):
        return False
    is_twin_word = any(k in hp for k in ("twintail", "twin tail", "pigtail", "twin braid", "double braid", "twin bun", "double bun", "two bun"))
    if st == "half_up":
        return any(k in hp for k in ("half up", "half-up"))
    if st == "high_pony":
        return "pony" in hp and not any(k in hp for k in ("low pony", "side pony", "twin"))
    if st == "low_pony":
        return "low pony" in hp
    if st == "side_pony":
        return "side pony" in hp
    if st == "short_twin":
        return any(k in hp for k in ("twintail", "twin tail", "pigtail")) and not any(k in hp for k in ("long", "waist-length", "braid"))
    if st == "braid":
        return "braid" in hp and "pony" not in hp and not is_twin_word
    if st == "bun":
        return any(k in hp for k in ("bun", "odango")) and "pony" not in hp and not is_twin_word
    if any(k in hp for k in ("pony", "braid", "bun", "odango", "chignon")) or is_twin_word:
        return False
    if st == "wolf_cut":
        return any(k in hp for k in ("wolf cut", "wolf_cut", "wolfcut", "mullet", "shaggy hair"))
    if st == "very_long":
        return any(k in hp for k in ("very long", "waist-length", "waist length", "thigh-length", "absurdly long", "hip-length"))
    if st == "bob":
        return "bob" in hp and "long" not in hp
    if st == "short":
        return ("short" in hp or "bob" in hp or "pixie" in hp or not hp) and "long" not in hp
    if st == "long":
        return "long" in hp and not any(
            k in hp for k in ("very long", "waist-length", "waist length", "thigh-length", "absurdly long", "hip-length", "wavy", "curly", "curls")
        )
    if st == "medium":
        return not any(k in hp for k in ("long hair", "very long", "waist-length", "thigh-length", "absurdly long", "hip-length", "short hair"))
    return False


def _resolve_hair_part_files(hair_part: str, frame: str) -> tuple[str, str]:
    """Resolve (hair_rgba_path, hair_mat_path) from a folder path or name under `<SEED_ROOT>/_hair_parts/`."""
    hp_dir = hair_part if os.path.isdir(hair_part) else os.path.join(SEED_ROOT, "_hair_parts", hair_part)
    part_name = os.path.basename(os.path.normpath(hp_dir))
    for stem in (f"hair-{part_name}-{frame}", f"hair-{frame}", f"seed-{part_name}-{frame}"):
        rp = os.path.join(hp_dir, f"{stem}.png")
        mp = os.path.join(hp_dir, f"{stem}-material.png")
        if os.path.isfile(rp) and os.path.isfile(mp):
            return rp, mp
    if os.path.isdir(hp_dir):
        suf = f"-{frame}-material.png"
        for fn in sorted(os.listdir(hp_dir)):
            if fn.endswith(suf) and (fn.startswith("hair-") or fn.startswith("seed-")) and not fn.startswith("hair-sub_under-"):
                mp = os.path.join(hp_dir, fn)
                rp = os.path.join(hp_dir, fn[: -len("-material.png")] + ".png")
                if os.path.isfile(rp):
                    return rp, mp
    raise FileNotFoundError(f"Missing hair-part frame '{frame}' in {hp_dir}")


def extract_hair_part_pack(src_dir: str, out_dir: str, part_name: str, style_prefix: str = "") -> list[str]:
    """Extract lightweight hair-only RGBA + HAIR/HAIR_TIE material PNGs from aligned sprite+material files."""
    os.makedirs(out_dir, exist_ok=True)
    pfx = f"seed-{style_prefix or part_name}-"
    written = []
    for fn in sorted(os.listdir(src_dir)):
        if not (fn.startswith(pfx) and fn.endswith(".png") and not fn.endswith("-material.png")):
            continue
        fr = fn[len(pfx) : -4]
        mp = os.path.join(src_dir, f"{pfx}{fr}-material.png")
        if not os.path.isfile(mp):
            continue
        with Image.open(os.path.join(src_dir, fn)) as im_s, Image.open(mp) as im_m:
            rgba = np.asarray(im_s.convert("RGBA")).copy()
            mat = np.asarray(im_m.convert("RGB")).copy()
        keep = _filter_min_area(match_colors(mat, [HAIR_RGB, HAIR_TIE_RGB]) & (rgba[:, :, 3] > 20), 30)
        rgba[~keep] = 0
        mat[~keep] = 0
        out_r = os.path.join(out_dir, f"hair-{part_name}-{fr}.png")
        out_m = os.path.join(out_dir, f"hair-{part_name}-{fr}-material.png")
        Image.fromarray(rgba, mode="RGBA").save(out_r)
        Image.fromarray(mat, mode="RGB").save(out_m)
        written.append(fr)
    return written


ANCHOR_KEYS = ("high_L", "high_R", "mid_L", "mid_R", "low_L", "low_R")


def default_frame_anchors(mat_1254: np.ndarray) -> dict:
    """Estimate initial 6 hair-attachment anchors (high/mid/low x L/R) + head angle for one frame."""
    h, w = mat_1254.shape[:2]
    m1024 = np.asarray(Image.fromarray(mat_1254).resize((1024, 1024), Image.Resampling.NEAREST))
    hair = match_colors(m1024, [HAIR_RGB, HAIR_TIE_RGB])
    skin = match_colors(m1024, [SKIN_RGB])
    eye = match_colors(m1024, [EYE_RGB])
    # Restrict skull centroid to within 75px of eyes/face-skin so long back hair does not tilt u_up
    if np.any(eye) and np.any(hair):
        ey, ex = np.where(eye)
        fc = np.array([float(ex.mean()), float(ey.mean())], dtype=np.float32)
        hy, hx = np.where(hair)
        hpts = np.column_stack([hx.astype(np.float32), hy.astype(np.float32)])
        tight_skull = hpts[np.linalg.norm(hpts - fc, axis=1) <= 72.0]
        tight_mask = np.zeros_like(hair)
        if len(tight_skull) >= 20:
            ts = tight_skull.astype(np.int32)
            tight_mask[ts[:, 1], ts[:, 0]] = True
            hf = _compute_head_hair_frame(m1024, tight_mask, skin)
        else:
            hf = _compute_head_hair_frame(m1024, hair, skin)
    else:
        hf = _compute_head_hair_frame(m1024, hair, skin)
    if hf is None:
        return {"ang": 0.0, **{k: [round(w * 0.5, 1), round(h * 0.2, 1)] for k in ANCHOR_KEYS}}
    sc, u_up, u_side, cd = hf["sc"], hf["u_up"], hf["u_side"], min(float(hf["crown_d"]), 68.0)
    # Blend tilted hair-to-face axis slightly back toward vertical on upright poses so R points sit cleanly outside brow
    s = w / 1024.0
    ang = float(np.degrees(np.arctan2(u_up[0], -u_up[1]))) * 0.65
    rad = np.radians(ang)
    u_a = np.array([np.sin(rad), -np.cos(rad)], dtype=np.float32)
    s_a = np.array([np.cos(rad), np.sin(rad)], dtype=np.float32)
    return {
        "ang": round(ang, 1),
        "high_L": [round(float(v), 1) for v in (sc + cd * 0.72 * u_a - 46.0 * s_a) * s],
        "high_R": [round(float(v), 1) for v in (sc + cd * 0.74 * u_a + 44.0 * s_a) * s],
        "mid_L":  [round(float(v), 1) for v in (sc + cd * 0.16 * u_a - 56.0 * s_a) * s],
        "mid_R":  [round(float(v), 1) for v in (sc + cd * 0.18 * u_a + 52.0 * s_a) * s],
        "low_L":  [round(float(v), 1) for v in (sc - cd * 0.52 * u_a - 56.0 * s_a) * s],
        "low_R":  [round(float(v), 1) for v in (sc - cd * 0.45 * u_a + 46.0 * s_a) * s],
    }


MODULAR_BACK_TAGS = {
    "slickback_base": "very short hair, slicked back hair, close-cropped hair",
    "back_long": "long hair, straight hair",
    "back_twintail": "twintails, long hair",
    "back_ponytail": "high ponytail, long hair",
    "back_bob": "short bob, bob cut, chin-length hair",
    "back_medium": "medium hair, shoulder-length hair",
    "back_very_long": "very long hair, waist-length hair, straight hair",
    "back_braid": "single braid, long braided hair",
    "back_low_pony": "low ponytail",
    "back_bun": "high hair bun, single tight topknot bun, hair pulled back",
    "back_wolf": "medium hair, shoulder-length hair, layered spiky hair, shaggy hair, flipped out ends",
    "back_twinbraid": "twin braids, long braided hair",
    "back_half_up": "half up, long hair, half-up half-down hair",
    "back_twin_bun": "double bun, twin hair buns, odango, hair pulled back",
    "back_two_side_up": "two-side up, long hair, half-up twin tails",
}
MODULAR_BANGS_TAGS = {
    "": "",
    "__none__": "bare forehead, no bangs",
    "bangs_parted": "parted bangs",
    "bangs_blunt": "blunt bangs",
    "bangs_sideswept": "side-swept bangs",
    "bangs_messy": "messy bangs, spiky bangs",
    "bangs_hime": "blunt bangs, hime cut, blunt sidelocks",
    "bangs_center": "center part, curtain bangs",
    "bangs_sidelocks": "parted bangs, long sidelocks, face-framing hair",
    "bangs_one_eye": "hair over one eye, asymmetrical bangs, diagonal bangs",
}
MODULAR_SUB_TAGS = {
    "sub_side_up_L": "one-side up",
    "sub_side_up_R": "one-side up",
    "sub_side_up_long_L": "side ponytail, long hair",
    "sub_side_up_long_R": "side ponytail, long hair",
    "sub_bun_L": "side hair bun",
    "sub_bun_R": "side hair bun",
    "sub_braid_L": "side braid, braided hair",
    "sub_braid_R": "side braid, braided hair",
    "sub_twin_drill": "twin drills, drill hair, ringlets",
    "sub_top_bun": "top bun, half bun",
    "sub_half_up": "half up",
    "sub_ahoge": "ahoge",
}


def _is_under_sub_part(name: str) -> bool:
    return name.startswith("sub_") and name.endswith("_R")


def _split_part_tokens(val: str) -> list[str]:
    out: list[str] = []
    for tok in (t.strip() for t in (val or "").split(",")):
        if tok and tok not in out:
            out.append(tok)
    return out


def compose_modular_hair_prompt(free_hair: str, hair_back: str = "", hair_bangs: str = "", hair_sub: str = "") -> str:
    """Ensure a modular character's hair prompt carries canonical back, bangs, and 69-frame sub tags."""
    chunks = [c.strip() for c in (free_hair or "").split(",") if c.strip()]
    low = ", ".join(chunks).lower()
    back_tags = [MODULAR_BACK_TAGS[b] for b in _split_part_tokens(hair_back) if b in MODULAR_BACK_TAGS]
    bangs_tag = MODULAR_BANGS_TAGS.get((hair_bangs or "").strip(), "")
    subs = [s for s in _split_part_tokens(hair_sub) if s.startswith("sub_")]
    pair_tags = (
        ("sub_side_up_L", "sub_side_up_R", "two-side up"),
        ("sub_side_up_long_L", "sub_side_up_long_R", "twintails, long hair"),
        ("sub_bun_L", "sub_bun_R", "double bun, twin hair buns, odango"),
        ("sub_braid_L", "sub_braid_R", "twin braids, long braided hair"),
    )
    paired: set[str] = set()
    sub_tags: list[str] = []
    for lk, rk, tag in pair_tags:
        if lk in subs and rk in subs:
            sub_tags.append(tag)
            paired.update((lk, rk))
    for tok in subs:
        if tok not in paired and tok in MODULAR_SUB_TAGS:
            sub_tags.append(MODULAR_SUB_TAGS[tok])
    for tag_group in (*back_tags, bangs_tag, *sub_tags):
        for tok in (t.strip() for t in tag_group.split(",") if t.strip()):
            tl = tok.lower()
            if tl not in low:
                chunks.append(tok)
                low = f"{low}, {tl}" if low else tl
    return ", ".join(chunks)


def _normalize_modular_args(
    hair_part: str = "",
    hair_sub: str = "",
    hair_back: str = "",
    hair_bangs: str = "",
) -> tuple[str, str, str]:
    """Resolve explicit hair_back / hair_bangs alongside legacy hair_part / hair_sub aliases."""
    back_tokens = _split_part_tokens((hair_back or "").strip() or (hair_part or "").strip())
    bangs = (hair_bangs or "").strip()
    rem_subs: list[str] = []
    for tok in _split_part_tokens(hair_sub):
        if tok == "__none__":
            continue
        if not bangs and tok.startswith("bangs_"):
            bangs = tok
        elif tok != bangs and tok not in rem_subs:
            rem_subs.append(tok)
    return ",".join(back_tokens), bangs, ",".join(rem_subs)


def _merge_bangs_sub(bangs: str = "", sub: str = "") -> str:
    items: list[str] = []
    for tok in [bangs, *(sub or "").split(",")]:
        t = (tok or "").strip()
        if t and t != "__none__" and t not in items:
            items.append(t)
    return ",".join(items)


def _load_seed_rgba_mat(
    style: str,
    frame: str,
    hair_part: str = "",
    hair_sub: str = "",
    hair_back: str = "",
    hair_bangs: str = "",
) -> tuple[np.ndarray, np.ndarray, str, str]:
    """Load sprite+material; for _bald_base, pre-composite _hair_parts layers directly onto the bald sprite."""
    hair_part, hair_bangs, hair_sub = _normalize_modular_args(hair_part, hair_sub, hair_back, hair_bangs)
    eff_sub = _merge_bangs_sub(hair_bangs, hair_sub)
    if style == "_bald_base":
        sprite_path = os.path.join(SEED_ROOT, "_bald_base", f"bald-{frame}.png")
        mat_path = os.path.join(SEED_ROOT, "_bald_base", f"bald-{frame}-material.png")
    else:
        stem = f"seed-{style}-{frame}"
        sprite_path = os.path.join(SEED_ROOT, style, f"{stem}.png")
        mat_path = os.path.join(SEED_ROOT, style, f"{stem}-material.png")
    if not os.path.exists(sprite_path) or not os.path.exists(mat_path):
        raise FileNotFoundError(f"Missing sprite/material for style='{style}' frame='{frame}'")
    with Image.open(sprite_path) as im_s, Image.open(mat_path) as im_m:
        orig_1254 = np.asarray(im_s.convert("RGBA")).copy()
        mat_1254 = np.asarray(im_m.convert("RGB")).copy()
    if style != "_bald_base":
        return orig_1254, mat_1254, hair_part, eff_sub

    under_names: list[str] = []
    over_names: list[str] = []
    rem_subs: list[str] = []
    for sub_item in [s.strip() for s in eff_sub.split(",") if s.strip()]:
        cand_sub = sub_item if os.path.isdir(sub_item) else os.path.join(SEED_ROOT, "_sub_parts", sub_item)
        if os.path.isfile(os.path.join(cand_sub, "meta.json")):
            rem_subs.append(sub_item)
        elif _is_under_sub_part(sub_item):
            under_names.append(sub_item)
        else:
            over_names.append(sub_item)
    back_names = _split_part_tokens(hair_part)
    layer_names: list[str] = under_names + back_names + over_names

    if layer_names:
        guard_cols = [
            EYE_RGB, GLOVE_MAIN_RGB, GLOVE_CUFF_RGB,
            BRA_MAIN_RGB, BRA_TRIM_RGB, SHORTS_MAIN_RGB, SHORTS_TRIM_RGB,
            BOOT_MAIN_RGB, BOOT_SOLE_RGB,
        ]
        body_guard = match_colors(mat_1254, guard_cols)
        for lname in layer_names:
            rp, mp = _resolve_hair_part_files(lname, frame)
            with Image.open(rp) as im_lr, Image.open(mp) as im_lm:
                lay_r = np.asarray(im_lr.convert("RGBA"))
                lay_m = np.asarray(im_lm.convert("RGB"))
            if lay_r.shape[:2] != orig_1254.shape[:2]:
                lay_r = np.asarray(Image.fromarray(lay_r, "RGBA").resize((orig_1254.shape[1], orig_1254.shape[0]), Image.Resampling.LANCZOS))
                lay_m = np.asarray(Image.fromarray(lay_m, "RGB").resize((mat_1254.shape[1], mat_1254.shape[0]), Image.Resampling.NEAREST))
            la = (lay_r[:, :, 3:4].astype(np.float32) / 255.0) * (~body_guard[:, :, None]).astype(np.float32)
            bg_a = orig_1254[:, :, 3:4].astype(np.float32) / 255.0
            out_a = la + bg_a * (1.0 - la)
            safe_a = np.where(out_a > 1e-4, out_a, 1.0)
            out_rgb = (lay_r[:, :, :3].astype(np.float32) * la + orig_1254[:, :, :3].astype(np.float32) * bg_a * (1.0 - la)) / safe_a
            orig_1254[:, :, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
            orig_1254[:, :, 3:4] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)
            is_tie = match_colors(lay_m, [HAIR_TIE_RGB]) & (lay_r[:, :, 3] > 90) & (~body_guard)
            is_hair = (lay_r[:, :, 3] > 90) & (~body_guard) & (~is_tie)
            mat_1254[is_hair] = HAIR_RGB
            mat_1254[is_tie] = HAIR_TIE_RGB
    return orig_1254, mat_1254, "", ",".join(rem_subs)


def load_or_init_anchors(style: str, anchors_path: str = "") -> tuple[dict, str]:
    """Load `<SEED_ROOT>/_anchors/<style>.json` (or anchors_path), auto-filling missing frames cleanly."""
    if style == "_bald_base":
        style = "short"
    path = anchors_path or os.path.join(SEED_ROOT, "_anchors", f"{style}.json")
    data = {"style": style, "size": [1254, 1254], "frames": {}}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            loaded = json.load(f)
        if isinstance(loaded, dict) and isinstance(loaded.get("frames"), dict):
            data = loaded
    frames_map = data.setdefault("frames", {})
    for fr in list_all_frames(style):
        if fr not in frames_map:
            mp = os.path.join(SEED_ROOT, style, f"seed-{style}-{fr}-material.png")
            if os.path.isfile(mp):
                with Image.open(mp) as im_m:
                    mat = np.asarray(im_m.convert("RGB"))
                data["size"] = [int(mat.shape[1]), int(mat.shape[0])]
                frames_map[fr] = default_frame_anchors(mat)
    return data, path


def extract_lr_sub_templates(
    src_rgba_path: str,
    src_mat_path: str,
    base_mat_path: str = "",
    ang_0: float = 5.0,
    anchor_pts: dict | None = None,
    tier: str = "mid",
) -> dict:
    """Split a reference sprite into independent Left & Right sub templates, anchored by pose points when given."""
    with Image.open(src_rgba_path) as im_r, Image.open(src_mat_path) as im_m:
        rgba = np.asarray(im_r.convert("RGBA"))
        mat = np.asarray(im_m.convert("RGB"))
    ties = match_colors(mat, [HAIR_TIE_RGB])
    hair = match_colors(mat, [HAIR_RGB])
    n_lbl, lbl, st, cent = cv2.connectedComponentsWithStats(ties.astype(np.uint8))
    comps = [(int(st[i, cv2.CC_STAT_AREA]), i, (float(cent[i][0]), float(cent[i][1]))) for i in range(1, n_lbl) if int(st[i, cv2.CC_STAT_AREA]) >= 15]
    assert len(comps) >= 2, f"Need >=2 tie components to split L/R templates, found {len(comps)}"
    if anchor_pts and f"{tier}_L" in anchor_pts and f"{tier}_R" in anchor_pts:
        cand = [c for c in comps if c[0] >= 220] or [c for c in comps if c[0] >= 40] or comps
        al, ar = anchor_pts[f"{tier}_L"], anchor_pts[f"{tier}_R"]
        c_L = min(cand, key=lambda c: (c[2][0] - al[0]) ** 2 + (c[2][1] - al[1]) ** 2)
        rem = [c for c in cand if c[1] != c_L[1]] or cand
        c_R = min(rem, key=lambda c: (c[2][0] - ar[0]) ** 2 + (c[2][1] - ar[1]) ** 2)
    else:
        top2 = sorted(sorted(comps, reverse=True)[:2], key=lambda t: t[2][0])
        c_L, c_R = top2[0], top2[1]
    ties_L = lbl == c_L[1]
    ties_R = lbl == c_R[1]
    ties = ties_L | ties_R
    pt_L, pt_R = c_L[2], c_R[2]

    face_guard = np.zeros_like(ties)
    base_hair = np.zeros_like(ties)
    if base_mat_path and os.path.isfile(base_mat_path):
        with Image.open(base_mat_path) as im_b:
            bm = np.asarray(im_b.convert("RGB"))
        skin_b = match_colors(bm, [SKIN_RGB])
        face_guard = cv2.dilate(skin_b.astype(np.uint8), np.ones((23, 23), np.uint8)) > 0
        base_hair = cv2.dilate(match_colors(bm, [HAIR_RGB, HAIR_TIE_RGB]).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    r_L = int(np.clip(2.0 * (c_L[0] ** 0.5), 36, 95)) | 1
    r_R = int(np.clip(1.9 * (c_R[0] ** 0.5), 30, 75)) | 1
    reach_L = cv2.dilate(ties_L.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_L + 1, 2 * r_L + 1))) > 0
    reach_R = cv2.dilate(ties_R.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_R + 1, 2 * r_R + 1))) > 0
    sub_cand = _filter_min_area((ties | (hair & (reach_L | reach_R) & (~face_guard) & (~base_hair))) & (rgba[:, :, 3] > 90), 60) | ties
    tie_seed = cv2.dilate(ties.astype(np.uint8), np.ones((19, 19), np.uint8)) > 0
    n_sc, s_lbl, _, _ = cv2.connectedComponentsWithStats(sub_cand.astype(np.uint8))
    keep_ids = set(np.unique(s_lbl[tie_seed])) - {0}
    sub_all = np.isin(s_lbl, list(keep_ids)) | ties

    ys, xs = np.where(sub_all)
    d2_L = (xs - pt_L[0]) ** 2 + (ys - pt_L[1]) ** 2
    d2_R = (xs - pt_R[0]) ** 2 + (ys - pt_R[1]) ** 2
    mask_L = np.zeros_like(ties)
    mask_R = np.zeros_like(ties)
    sel_L = d2_L <= d2_R
    mask_L[ys[sel_L], xs[sel_L]] = True
    mask_R[ys[~sel_L], xs[~sel_L]] = True
    out = {"ang_0": float(ang_0)}
    for side, m_s, pt in (("L", mask_L, pt_L), ("R", mask_R, pt_R)):
        out[side] = (
            np.where(m_s[:, :, None], rgba, 0),
            np.where(m_s[:, :, None], mat, 0),
            pt,
        )
    return out


def select_sub_pose_group(frame: str, ang: float) -> str:
    """Bucket a motion frame into upright/lying/prone so each pose uses a physics-matched sub template."""
    if frame.startswith("backfall-") or ang <= -10.0:
        return "lying"
    if frame.startswith(("getup-1", "getup-2", "goesdown-", "canvas_rise-4", "hit_body-1")) or ang >= 28.0:
        return "prone"
    return "upright"


def load_standalone_sub_pack(sub_dir: str) -> dict:
    """Load standalone `<group>_L/R.png` + `meta.json` sprites generated under `assets/the-seed/_sub_parts/<name>`."""
    sd = sub_dir if os.path.isdir(sub_dir) else os.path.join(SEED_ROOT, "_sub_parts", sub_dir)
    with open(os.path.join(sd, "meta.json"), encoding="utf-8") as mf:
        meta = json.load(mf)
    groups = {}
    for grp, info in meta.items():
        if grp == "placement" or not isinstance(info, dict) or "ang_0" not in info:
            continue
        g_entry = {"ang_0": float(info["ang_0"])}
        for side in ("L", "R", "C"):
            p_r = os.path.join(sd, f"{grp}_{side}.png")
            p_m = os.path.join(sd, f"{grp}_{side}-material.png")
            if not (os.path.isfile(p_r) and os.path.isfile(p_m) and side in info):
                continue
            with Image.open(p_r) as ir, Image.open(p_m) as im:
                g_entry[side] = (
                    np.asarray(ir.convert("RGBA")),
                    np.asarray(im.convert("RGB")),
                    (float(info[side][0]), float(info[side][1])),
                )
        groups[grp] = g_entry
    return {
        "default": "upright" if "upright" in groups else next(iter(groups)),
        "groups": groups,
        "placement": meta.get("placement", {}),
    }


def stamp_lr_sub_zorder(
    templates: dict,
    frame_anchors: dict,
    base_rgba: np.ndarray,
    base_mat: np.ndarray,
    frame: str = "",
    r_scale: float = 0.85,
    l_scale: float = 0.92,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Warp L/R sub parts onto `(underlay, overlay)` layers using eye/head facing direction so far-side parts stay behind bangs."""
    h, w = base_rgba.shape[:2]
    pl = templates.get("placement", {})
    ang = float(frame_anchors.get("ang", templates.get("ang_0", 5.0)))
    grp = "upright" if pl.get("skull_rigid") else (select_sub_pose_group(frame, ang) if ("groups" in templates and frame) else templates.get("default", "upright"))
    tpl = (templates["groups"].get(grp) or next(iter(templates["groups"].values()))) if "groups" in templates else templates
    if pl.get("skull_axis") == "hm_lm" and all(k in frame_anchors for k in ("high_L", "high_R", "low_L", "low_R")):
        hm_p = 0.5 * (np.array(frame_anchors["high_L"], np.float32) + np.array(frame_anchors["high_R"], np.float32))
        lm_p = 0.5 * (np.array(frame_anchors["low_L"], np.float32) + np.array(frame_anchors["low_R"], np.float32))
        v_up = hm_p - lm_p
        ang = math.degrees(math.atan2(float(v_up[0]), float(-v_up[1])))
    elif pl.get("skull_rigid") and "high_L" in frame_anchors and "high_R" in frame_anchors:
        hl_a, hr_a = frame_anchors["high_L"], frame_anchors["high_R"]
        ang = math.degrees(math.atan2(float(hr_a[1]) - float(hl_a[1]), float(hr_a[0]) - float(hl_a[0])))
    da = ang - float(tpl["ang_0"])

    eye_m = match_colors(base_mat, [EYE_RGB])
    hair_m = match_colors(base_mat, [HAIR_RGB])
    face_left = (frame == "hit_hook_big-2") or (
        int(eye_m.sum()) >= 30 and np.any(hair_m) and float(np.where(eye_m)[1].mean()) < float(np.where(hair_m)[1].mean()) - 15.0
    )
    under_side = "L" if face_left else "R"
    over_side = "R" if face_left else "L"
    fg_gear = cv2.dilate(
        match_colors(base_mat, [BRA_MAIN_RGB, BRA_TRIM_RGB, GLOVE_MAIN_RGB, GLOVE_CUFF_RGB]).astype(np.uint8),
        np.ones((5, 5), np.uint8),
    ) > 0
    face_body = fg_gear | (
        cv2.dilate(match_colors(base_mat, [SKIN_RGB, EYE_RGB]).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    )

    main_h = match_colors(base_mat, [HAIR_RGB]) & (base_rgba[:, :, 3] > 128)
    main_rgb = base_rgba[:, :, :3].astype(np.float32) / 255.0
    main_lum = 0.299 * main_rgb[:, :, 0] + 0.587 * main_rgb[:, :, 1] + 0.114 * main_rgb[:, :, 2]
    body_h = main_h & (main_lum >= 0.22) & (main_lum <= 0.68)
    if not np.any(body_h):
        body_h = main_h
    main_hair_rgb = tuple(int(v) for v in np.median(base_rgba[body_h, :3], axis=0)) if np.any(body_h) else None

    def _warp_at(
        pr: np.ndarray,
        pm: np.ndarray,
        px: float,
        py: float,
        tx: float,
        ty: float,
        scale: float,
        rot: float,
        sx_val: float = 1.0,
        flip_x: bool = False,
        clip_face: bool = True,
        clip_hair: bool = False,
        clip_hair_strict: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        if flip_x:
            pr = pr[:, ::-1, :].copy()
            pm = pm[:, ::-1, :].copy()
            px = float(pr.shape[1] - 1) - px
        if sx_val != 1.0:
            Ms = np.array([[sx_val, 0.0, px * (1.0 - sx_val)], [0.0, 1.0, 0.0]], dtype=np.float32)
            pr = cv2.warpAffine(pr, Ms, (pr.shape[1], pr.shape[0]), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
            pm = cv2.warpAffine(pm, Ms, (pm.shape[1], pm.shape[0]), flags=cv2.INTER_NEAREST, borderValue=(0, 0, 0))
        M = cv2.getRotationMatrix2D((px, py), rot, scale)
        M[0, 2] += tx - px
        M[1, 2] += ty - py
        wr = cv2.warpAffine(pr, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        wm = cv2.warpAffine(pm, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=(0, 0, 0))
        clip_mask = face_body if clip_face else fg_gear
        keep = match_colors(wm, [HAIR_RGB, HAIR_TIE_RGB]) & (wr[:, :, 3] > 60) & (~clip_mask)
        if clip_face and not clip_hair and pl.get("over_face"):
            keep = _filter_min_area(keep, 120)
        if clip_hair:
            keep &= hair_m if clip_hair_strict else (cv2.dilate(hair_m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        wr_c = np.where(keep[:, :, None], wr, 0)
        wm_c = np.where(keep[:, :, None], wm, 0)
        if main_hair_rgb is not None:
            sub_h_m = match_colors(wm_c, [HAIR_RGB]) & keep
            wr_c = recolor_part(wr_c, sub_h_m, main_hair_rgb, spec_strength=0.22)
        return wr_c, wm_c

    def _warp(
        side: str,
        w_mid: float,
        scale: float,
        rot_override: float | None = None,
        sx_val: float = 1.0,
        dx_shift: float = 0.0,
        dy_shift: float = 0.0,
        use_tpl: dict | None = None,
        clip_face: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        pr, pm, (px, py) = (use_tpl or tpl)[side]
        hx, hy = frame_anchors[f"high_{side}"]
        mx, my = frame_anchors[f"mid_{side}"]
        tx, ty = hx * (1.0 - w_mid) + mx * w_mid + dx_shift, hy * (1.0 - w_mid) + my * w_mid + dy_shift
        rot = -da if rot_override is None else rot_override
        return _warp_at(pr, pm, px, py, tx, ty, scale, rot, sx_val=sx_val, clip_face=clip_face)

    mode = pl.get("mode", "lr")
    r_sc = float(pl.get("r_scale", r_scale))
    l_sc = float(pl.get("l_scale", l_scale))
    empty_lay = (np.zeros((h, w, 4), dtype=np.uint8), np.zeros((h, w, 3), dtype=np.uint8))

    if mode == "crown":
        key_c = "C" if "C" in tpl else ("L" if "L" in tpl else "R")
        pr, pm, (px, py) = tpl[key_c]
        hl, hr = frame_anchors["high_L"], frame_anchors["high_R"]
        ll, lr = frame_anchors["low_L"], frame_anchors["low_R"]
        if pl.get("up_crown"):
            # Orient headband from true skull up vector (hm - lm) so tilted poses never flip or overhang forehead
            hm_u = 0.5 * (np.array(hl, np.float32) + np.array(hr, np.float32))
            lm_u = 0.5 * (np.array(ll, np.float32) + np.array(lr, np.float32))
            vu = hm_u - lm_u
            vn_u = max(1e-4, float(np.linalg.norm(vu)))
            ux, uy = float(vu[0]) / vn_u, float(vu[1]) / vn_u
            ang_up = math.degrees(math.atan2(ux, -uy))
            w_part = 0.62 if face_left else 0.38
            mx = float(hl[0]) * (1.0 - w_part) + float(hr[0]) * w_part
            my = float(hl[1]) * (1.0 - w_part) + float(hr[1]) * w_part
            crown_t = 40.0
            for step_t in range(12, 95, 2):
                sx_i, sy_i = int(round(mx + ux * step_t)), int(round(my + uy * step_t))
                if 0 <= sx_i < w and 0 <= sy_i < h and hair_m[sy_i, sx_i]:
                    crown_t = float(step_t)
            sink = float(pl.get("crown_sink", 26.0))
            tx, ty = mx + ux * (crown_t - sink), my + uy * (crown_t - sink)
            hw_u = float(np.linalg.norm(np.array(hr, np.float32) - np.array(hl, np.float32)))
            band_sc = l_sc * max(0.84, min(1.02, hw_u / 110.0))
            rot_c = -(ang_up + (10.0 if face_left else -10.0))
            return empty_lay, _warp_at(
                pr, pm, px, py, tx, ty, band_sc, rot_c, flip_x=face_left,
                clip_hair=bool(pl.get("clip_hair", True)),
                clip_hair_strict=bool(pl.get("clip_hair_strict", False)),
            )
        # Use frame's calibrated head tilt `ang` and anchor on the top crown crest
        rad_a = math.radians(ang)
        ux, uy = math.sin(rad_a), -math.cos(rad_a)
        w_part = 0.58 if face_left else 0.42
        mx = float(hl[0]) * (1.0 - w_part) + float(hr[0]) * w_part
        my = float(hl[1]) * (1.0 - w_part) + float(hr[1]) * w_part
        crown_t = 40.0
        for step_t in range(16, 95, 2):
            sx_i, sy_i = int(round(mx + ux * step_t)), int(round(my + uy * step_t))
            if 0 <= sx_i < w and 0 <= sy_i < h and hair_m[sy_i, sx_i]:
                crown_t = float(step_t)
        if "crown_max" in pl:
            crown_t = min(crown_t, float(pl["crown_max"]))
        sink = float(pl.get("crown_sink", 5.0))
        tx, ty = mx + ux * (crown_t - sink), my + uy * (crown_t - sink)
        eff_ang0 = -float(tpl["ang_0"]) if (face_left and pl.get("skull_axis")) else float(tpl["ang_0"])
        rot_c = -(ang - eff_ang0)
        return empty_lay, _warp_at(
            pr, pm, px, py, tx, ty, l_sc, rot_c, flip_x=face_left,
            clip_hair=bool(pl.get("clip_hair", False)),
            clip_hair_strict=bool(pl.get("clip_hair_strict", False)),
        )

    if mode == "eye_cover":
        key_c = "C" if "C" in tpl else next(iter(tpl))
        pr, pm, (px, py) = tpl[key_c]
        hl, hr = frame_anchors["high_L"], frame_anchors["high_R"]
        ll, lr = frame_anchors["low_L"], frame_anchors["low_R"]
        vr_e = np.array([float(hr[0] - hl[0]), float(hr[1] - hl[1])], dtype=np.float32)
        ur_e = vr_e / max(1e-4, float(np.linalg.norm(vr_e)))
        rot_e = -math.degrees(math.atan2(float(vr_e[1]), float(vr_e[0])))
        pts: list = []
        if np.any(eye_m):
            n_e, _, est, ecen = cv2.connectedComponentsWithStats(eye_m.astype(np.uint8))
            pts = sorted(
                [ecen[k] for k in range(1, n_e) if est[k, cv2.CC_STAT_AREA] >= 10],
                key=lambda c: float(c[0] * ur_e[0] + c[1] * ur_e[1]),
            )
        if not pts:
            # Closed-eye poses: detect interior closed eyelash strokes strictly inside face skin so any head tilt hits the near eye
            hm_e = 0.25 * (np.array(hl, np.float32) + np.array(hr, np.float32) + np.array(ll, np.float32) + np.array(lr, np.float32))
            yy_e, xx_e = np.mgrid[0:h, 0:w].astype(np.float32)
            hb_e = ((xx_e - hm_e[0]) ** 2 + (yy_e - hm_e[1]) ** 2) < (115.0 * l_sc) ** 2
            sk_e = match_colors(base_mat, [SKIN_RGB]) & (base_rgba[:, :, 3] > 60) & hb_e
            hull_e = cv2.morphologyEx(sk_e.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) > 0
            fd_e = (cv2.erode(hull_e.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (base_rgba[:, :, :3].max(axis=-1) < 105) & (base_rgba[:, :, 3] > 60) & (~hair_m)
            if np.any(fd_e):
                vx_e = 0.5 * ((np.array(hr, float) - np.array(hl, float)) + (np.array(lr, float) - np.array(ll, float)))
                vy_e = 0.5 * ((np.array(ll, float) - np.array(hl, float)) + (np.array(lr, float) - np.array(hr, float)))
                M_inv = np.linalg.pinv(np.column_stack([vx_e, vy_e]))
                n_d, _, dst, dcen = cv2.connectedComponentsWithStats(fd_e.astype(np.uint8))
                for k in range(1, n_d):
                    if dst[k, cv2.CC_STAT_AREA] < 18:
                        continue
                    ab_k = (dcen[k] - np.array(hl, float)) @ M_inv.T
                    if 0.10 <= float(ab_k[0]) <= 1.55 and 0.25 <= float(ab_k[1]) <= 1.20:
                        pts.append(dcen[k])
                pts.sort(key=lambda c: float(c[0] * ur_e[0] + c[1] * ur_e[1]))
        if pts:
            target_e = pts[-1] if face_left else pts[0]
            rad_e = math.radians(-rot_e)
            # Offset 18px above eye center along brow normal so bang root tucks into hairline and tips cover lower lash
            tx = float(target_e[0]) + math.sin(rad_e) * 18.0 + float(pl.get("dx_e", 0.0)) * (-1.0 if face_left else 1.0)
            ty = float(target_e[1]) - math.cos(rad_e) * 18.0 + float(pl.get("dy_e", 0.0))
            return empty_lay, _warp_at(pr, pm, px, py, tx, ty, l_sc, rot_e, flip_x=face_left, clip_face=False)
        # Fallback if neither open eye nor interior closed-eye stroke was found
        w_side = 0.50 if face_left else 0.47
        bx = float(hl[0]) * (1.0 - w_side) + float(hr[0]) * w_side
        by = float(hl[1]) * (1.0 - w_side) + float(hr[1]) * w_side
        cx_s = float(ll[0]) * (1.0 - w_side) + float(lr[0]) * w_side
        cy_s = float(ll[1]) * (1.0 - w_side) + float(lr[1]) * w_side
        tx = 0.45 * bx + 0.55 * cx_s + float(pl.get("dx_e", 0.0)) * (-1.0 if face_left else 1.0)
        ty = 0.45 * by + 0.55 * cy_s + float(pl.get("dy_e", 0.0))
        return empty_lay, _warp_at(pr, pm, px, py, tx, ty, l_sc, rot_e, flip_x=face_left, clip_face=False)

    if mode == "back":
        use_tpl = (templates["groups"].get("lying") or tpl) if (frame == "hit_hook_big-2" and pl.get("hhb_whip", True) and "groups" in templates) else tpl
        key_b = "C" if "C" in use_tpl else ("L" if "L" in use_tpl else "R")
        pr, pm, (px, py) = use_tpl[key_b]
        w_grp = float(pl.get("w_grp", 0.55))
        w_o = float(pl.get("w_o", 0.80)) if grp == "upright" else w_grp
        dx_b = float(pl.get("dx_b", 6.0)) * (1.0 if face_left else -1.0)
        dy_b = float(pl.get("dy_b", 4.0))
        if frame == "hit_hook_big-2" and pl.get("hhb_whip", True):
            hx, hy = frame_anchors["high_R"]
            mx, my = frame_anchors["mid_R"]
            tx, ty = hx * 0.05 + mx * 0.95 + 2.0, hy * 0.05 + my * 0.95 + 8.0
            return empty_lay, _warp_at(pr, pm, px, py, tx, ty, l_sc, 64.0, flip_x=True)
        hx, hy = frame_anchors[f"high_{over_side}"]
        mx, my = frame_anchors[f"mid_{over_side}"]
        tx, ty = hx * (1.0 - w_o) + mx * w_o + dx_b, hy * (1.0 - w_o) + my * w_o + dy_b
        return empty_lay, _warp_at(pr, pm, px, py, tx, ty, l_sc, -da, flip_x=face_left)

    if frame == "hit_hook_big-2" and pl.get("hhb_whip", True):
        # Left-facing whip pose: tuck far L behind left brow and sweep near R rightward with lying template
        tpl_r = templates["groups"].get("lying") or tpl if "groups" in templates else tpl
        return _warp("L", 1.0, 0.68, 18.0, 0.42, 14.0, 20.0), _warp("R", 0.95, 0.90, 66.0, 1.0, 2.0, 8.0, tpl_r)

    if pl.get("skull_rigid"):
        # Rigid skull attachment (e.g. twin_bun): align to skull axis & pull far bun inward along skull tangent across all poses
        sx_u = float(pl.get("sx_u", 0.78))
        dx_val = float(pl.get("dx_u", 7.0))
        dx_s = dx_val if face_left else -dx_val
        rad_sk = math.radians(ang)
        w_u = float(pl.get("w_u", 0.08))
        w_o = float(pl.get("w_o", 0.16))
        is_prone = bool(frame and select_sub_pose_group(frame, ang) == "prone")
        over_cf = True if (pl.get("over_face") and is_prone) else (not bool(pl.get("over_face", False)))
        return _warp(under_side, w_u, r_sc, -da, sx_u, dx_s * math.cos(rad_sk), dx_s * math.sin(rad_sk)), _warp(over_side, w_o, l_sc, -da, clip_face=over_cf)

    # Align both sides with -da; foreshorten & tuck upright far-side tail tightly behind bangs
    tuck_val = float(pl.get("tuck", 30.0))
    tuck = (tuck_val if face_left else -tuck_val) if grp == "upright" else 0.0
    sx_u = float(pl.get("sx_u", 0.42)) if grp == "upright" else 1.0
    dx_val = float(pl.get("dx_u", 9.0))
    dx_u = (dx_val if face_left else -dx_val) if grp == "upright" else 0.0
    w_grp = float(pl.get("w_grp", 0.55))
    w_u = float(pl.get("w_u", 0.45)) if grp == "upright" else w_grp
    w_o = float(pl.get("w_o", 0.85)) if grp == "upright" else w_grp
    return _warp(under_side, w_u, r_sc, -da + tuck, sx_u, dx_u), _warp(over_side, w_o, l_sc, -da)


def stamp_lr_sub_frame(templates: dict, frame_anchors: dict, tier: str = "mid", size: tuple[int, int] = (1254, 1254), r_scale: float = 0.90, frame: str = "") -> tuple[np.ndarray, np.ndarray]:
    """Stamp L and R sub templates independently onto one frame's `<tier>_L` & `<tier>_R` anchor points."""
    ang = float(frame_anchors.get("ang", templates.get("ang_0", 5.0)))
    if "groups" in templates:
        grp = select_sub_pose_group(frame, ang) if frame else templates.get("default", "upright")
        templates = templates["groups"].get(grp) or next(iter(templates["groups"].values()))
    w, h = size
    ang = float(frame_anchors.get("ang", templates["ang_0"]))
    da = ang - float(templates["ang_0"])
    canvas_r = np.zeros((h, w, 4), dtype=np.uint8)
    canvas_m = np.zeros((h, w, 3), dtype=np.uint8)
    for side, scale in (("R", r_scale), ("L", 1.0)):
        key = f"{tier}_{side}"
        if key not in frame_anchors:
            continue
        tx, ty = float(frame_anchors[key][0]), float(frame_anchors[key][1])
        tpl_r, tpl_m, (px, py) = templates[side]
        M = cv2.getRotationMatrix2D((px, py), -da, scale)
        M[0, 2] += tx - px
        M[1, 2] += ty - py
        wr = cv2.warpAffine(tpl_r, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        wm = cv2.warpAffine(tpl_m, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=(0, 0, 0))
        keep = match_colors(wm, [HAIR_RGB, HAIR_TIE_RGB]) & (wr[:, :, 3] > 40)
        canvas_r[keep] = wr[keep]
        canvas_m[keep] = wm[keep]
    return canvas_r, canvas_m


_FIXED_HAIR_BACKS = frozenset({"back_twinbraid", "back_braid", "back_twintail", "back_ponytail", "back_low_pony", "back_half_up", "back_twin_bun", "back_two_side_up"})


def resolve_seed_hair_match(style: str, hair_prompt: str, orig_hair_part: str = "", hair_autonomy: str = "auto") -> bool:
    """Decide whether to lock hair to the seed/part Canny (True=fixed) or let it follow standing ref (False=free)."""
    hp_low = (hair_prompt or "").lower()
    if style == "_bald_base" and orig_hair_part:
        mode = (hair_autonomy or "auto").strip().lower()
        if mode == "free":
            return False
        if any(k in hp_low for k in ("wavy", "curly", "curls", "drill")):
            return False
        if mode == "fixed":
            return True
        return any(b in _FIXED_HAIR_BACKS for b in _split_part_tokens(orig_hair_part))
    return _seed_style_matches_hair(style, hair_prompt)


def prepare_inputs(
    style: str,
    frame: str,
    skirt: bool,
    work_prefix: str,
    skirt_rgb: tuple[int, int, int] = (12, 144, 158),
    match_outfit: bool = False,
    hair_prompt: str = "",
    eye_rgb: tuple[int, int, int] | None = None,
    cuff_rgb: tuple[int, int, int] | None = None,
    glove_rgb: tuple[int, int, int] | None = None,
    boot_rgb: tuple[int, int, int] | None = None,
    topless: bool = False,
    body_type: str = "standard",
    shorts_rgb: tuple[int, int, int] | None = None,
    trim_rgb: tuple[int, int, int] | None = None,
    sole_rgb: tuple[int, int, int] | None = None,
    extra_prompt: str = "",
    split_passes: bool = False,
    hair_part: str = "",
    hair_sub: str = "",
    hair_back: str = "",
    hair_bangs: str = "",
    hair_autonomy: str = "auto",
) -> tuple[str, str, str, dict]:
    stem = f"seed-{style}-{frame}"
    forehead_open = is_forehead_open(hair_prompt)
    fh_base_applied = False
    size = 1024
    sc_k = size / 1024.0
    def _ks(val: int) -> int:
        return max(3, int(round(val * sc_k)) | 1)
    hair_part, hair_bangs, hair_sub = _normalize_modular_args(hair_part, hair_sub, hair_back, hair_bangs)
    orig_hair_part = hair_part
    orig_1254, mat_1254, hair_part, hair_sub = _load_seed_rgba_mat(
        style, frame, hair_part, hair_sub, hair_back=hair_part, hair_bangs=hair_bangs,
    )
    if forehead_open and style != "_bald_base":
        orig_1254, mat_1254, fh_base_applied = apply_forehead_base(orig_1254, mat_1254, style, frame)
    slim_px = resolve_slim_px(body_type)
    if slim_px > 0:
        orig_1254, mat_1254 = apply_slender_body(orig_1254, mat_1254, slim_px)
    if match_outfit:
        orig_1254 = recolor_outfit(
            orig_1254, mat_1254, skirt_rgb, include_shorts=True,
            eye_rgb=eye_rgb, cuff_rgb=cuff_rgb, glove_rgb=glove_rgb, boot_rgb=boot_rgb,
            shorts_rgb=shorts_rgb, trim_rgb=trim_rgb, sole_rgb=sole_rgb,
        )
    elif eye_rgb is not None or cuff_rgb is not None or glove_rgb is not None or boot_rgb is not None:
        if glove_rgb is not None:
            orig_1254 = recolor_part(orig_1254, match_colors(mat_1254, [GLOVE_MAIN_RGB]), glove_rgb)
        if cuff_rgb is not None:
            orig_1254 = recolor_part(orig_1254, match_colors(mat_1254, [GLOVE_CUFF_RGB]), cuff_rgb)
        if boot_rgb is not None:
            orig_1254 = recolor_part(orig_1254, match_colors(mat_1254, [BOOT_MAIN_RGB]), boot_rgb)
        if eye_rgb is not None:
            orig_1254 = recolor_part(orig_1254, _iris_mask(orig_1254, mat_1254), eye_rgb)
    rgba_work = np.asarray(Image.fromarray(orig_1254, mode="RGBA").resize((size, size), Image.Resampling.LANCZOS))
    mat_work = np.asarray(Image.fromarray(mat_1254, mode="RGB").resize((size, size), Image.Resampling.NEAREST))

    # White background composite at SDXL 1280 resolution (avoids 1024->1254 upscale blur)
    white = Image.new("RGBA", (size, size), (255, 255, 255, 255))
    white.paste(Image.fromarray(rgba_work, mode="RGBA"), (0, 0), Image.fromarray(rgba_work, mode="RGBA"))
    rgb_work = np.asarray(white.convert("RGB"))

    hair_raw, hair_clean, eye_protect, has_open_eye = build_face_hair_masks(mat_work)
    eye_protect = eye_protect & (~hair_raw)
    shorts_raw = _filter_min_area(match_colors(mat_work, [SHORTS_MAIN_RGB, SHORTS_TRIM_RGB]), 50)
    bra_raw = match_colors(mat_work, [BRA_MAIN_RGB, BRA_TRIM_RGB])
    boots_raw = _filter_min_area(match_colors(mat_work, [BOOT_MAIN_RGB, BOOT_SOLE_RGB]), 200)
    skin_raw = match_colors(mat_work, [SKIN_RGB])
    opaque = rgba_work[:, :, 3] > 128
    # Use alpha silhouette (not material != 0) so black closed eyes/mouths/outlines stay solid inside body_solid
    body_solid = cv2.morphologyEx((opaque & ~hair_raw).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0

    hp_low = hair_prompt.lower()
    tie_raw = match_colors(mat_work, [HAIR_TIE_RGB])
    has_seed_ties = np.any(tie_raw)
    is_twin_tails = ("twintail" in hp_low or "twin tail" in hp_low or ("twin" in hp_low and "braid" not in hp_low))
    is_twin_up = is_twin_tails or any(k in hp_low for k in ("two-side up", "two side up", "half twin", "half-twin", "half up", "half-up", "pigtail"))
    is_one_side_up = _is_one_side_up_prompt(hp_low)
    one_side_sign = _resolve_one_side_sign(hp_low)
    is_tied_up = is_twin_up or is_one_side_up or any(k in hp_low for k in ("pony", "bun", "updo"))
    seed_hair_match = resolve_seed_hair_match(style, hair_prompt, orig_hair_part, hair_autonomy)

    if seed_hair_match:
        # Preserve frame-by-frame animated seed silhouette using a tight halo instead of wide empty-space hair expansion
        hair_exp = cv2.dilate(hair_clean.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_ks(19), _ks(19))), iterations=1) > 0
    else:
        # Asymmetric hair growth: cv2.dilate shifts toward opposite side of kernel center (top half -> down, right half -> left)
        k_round = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_ks(109), _ks(109)))
        hair_exp = cv2.dilate(hair_clean.astype(np.uint8), k_round, iterations=1) > 0
        kl_h, kl_w = _ks(95), _ks(121)
        yy_l, xx_l = np.ogrid[:kl_h, :kl_w]
        ry_l, rx_l = kl_h / 2.0, kl_w / 2.0
        k_left = (((yy_l - ry_l) / max(1.0, ry_l)) ** 2 + ((xx_l - rx_l) / max(1.0, rx_l)) ** 2 <= 1.0).astype(np.uint8)
        k_left[: int(round(35 * sc_k)), :] = 0
        k_left[:, : int(round(50 * sc_k))] = 0  # stretches up and leftward behind head with curved outer corner
        hair_exp |= cv2.dilate(hair_clean.astype(np.uint8), k_left, iterations=1) > 0
        if any(k in hp_low for k in ("long", "twin", "drill", "tail", "side up", "side-up", "pigtail")):
            # Allow long hair / twintails / two-side-up tails to grow downward & backward behind torso
            kt_h, kt_w = _ks(281), _ks(241)
            k_tail = np.zeros((kt_h, kt_w), np.uint8)
            k_tail[: int(round(145 * sc_k)), int(round(95 * sc_k)):] = 1
            hair_exp |= cv2.dilate(hair_clean.astype(np.uint8), k_tail, iterations=1) > 0
        if is_tied_up:
            k_up = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_ks(75), _ks(75)))
            hair_exp |= cv2.dilate(hair_clean.astype(np.uint8), k_up, iterations=1) > 0

    head_info = _compute_head_hair_frame(mat_work, hair_raw, skin_raw, rgba_work=rgba_work, bra_raw=bra_raw)
    crown_lock = np.zeros_like(hair_raw)
    twin_tuft_mask = np.zeros_like(hair_raw)
    twin_tie_mask = np.zeros_like(hair_raw)
    long_tail_match = (
        (style or "").strip().lower() == "long"
        and any(k in hp_low for k in ("long", "waist-length"))
        and (not _has_textured_hair_prompt(hp_low))
    )
    head_zone_135 = np.ones_like(hair_raw)
    active_one_side_sign: float | None = None
    if (not seed_hair_match) and (head_info is not None):
        sc, crown_c, u_up, u_side = head_info["sc"], head_info["crown_c"], head_info["u_up"], head_info["u_side"]
        crown_d, max_seed_up = head_info["crown_d"], head_info["max_seed_up"]
        ys_g, xs_g = np.mgrid[0:size, 0:size].astype(np.float32)
        dx_g, dy_g = xs_g - float(sc[0]), ys_g - float(sc[1])
        dx_c, dy_c = xs_g - float(crown_c[0]), ys_g - float(crown_c[1])
        dist2_crown = dx_c * dx_c + dy_c * dy_c
        head_zone_135 = dist2_crown <= ((140.0 * sc_k) ** 2)
        if long_tail_match:
            # Long seed already supplies flowing locks; keep head (59px) full for side-up tufts and tail (25px) snug
            head_tight = cv2.dilate(hair_clean.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_ks(59), _ks(59))), iterations=1) > 0
            tail_tight = cv2.dilate(hair_clean.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_ks(25), _ks(25))), iterations=1) > 0
            hair_exp = np.where(head_zone_135, head_tight, tail_tight)
        head_band = dist2_crown <= ((175.0 * sc_k) ** 2)
        up_proj = dx_g * float(u_up[0]) + dy_g * float(u_up[1])
        side_proj = dx_g * float(u_side[0]) + dy_g * float(u_side[1])
        hair_raw_edge = hair_raw & (~(cv2.erode(hair_raw.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0))
        if not is_tied_up:
            # Relax skull dome guard on wavy/curly prompts so top locks wave instead of clamping smooth
            crown_w = 18.0 if _has_textured_hair_prompt(hp_low) else 45.0
            crown_headroom = 30.0 if _has_textured_hair_prompt(hp_low) else 24.0
            crown_lock = hair_raw_edge & head_band & (up_proj >= crown_d - 14.0 * sc_k) & (np.abs(side_proj) <= crown_w * sc_k)
            hair_exp[head_band & (up_proj > crown_d + crown_headroom * sc_k)] = False
            if any(k in hp_low for k in ("very long", "waist", "hip", "long hair")):
                # Give long hair an oriented trailing corridor behind back/neck so tilted poses reach waist length
                hair_exp |= _ellipse_mask((size, size), sc - 175.0 * sc_k * u_up - 75.0 * sc_k * u_side, u_up, u_side, 215.0 * sc_k, 85.0 * sc_k)
        elif has_seed_ties:
            crown_lock = hair_raw_edge & head_band & (up_proj >= crown_d - 14.0 * sc_k) & (np.abs(side_proj) <= 32.0 * sc_k)
            hair_exp[head_band & (up_proj > max_seed_up + 68.0 * sc_k)] = False
            if is_one_side_up:
                active_one_side_sign = (1.0 if float(np.median(side_proj[tie_raw])) >= 0.0 else -1.0) if np.any(tie_raw) else one_side_sign
        else:
            # Lock narrow center apex height while keeping skull ceiling snug (+16px) so only twin/side tufts flare
            crown_lock = hair_raw_edge & head_band & (up_proj >= crown_d - 12.0 * sc_k) & (np.abs(side_proj) <= 18.0 * sc_k)
            hair_exp[head_band & (up_proj > crown_d + 16.0 * sc_k)] = False
            if (is_twin_up or is_one_side_up) and not (orig_hair_part or hair_part or hair_sub):
                if is_one_side_up:
                    active_one_side_sign = one_side_sign
                hair_center_ok = hair_raw & head_zone_135
                tuft_parts = []
                tie_parts = []
                side_specs = (
                    ((-1.0, 10.0, 6.5, 28.0, 14.0), (1.0, 9.5, 6.0, 26.0, 13.0))
                    if is_twin_up
                    else ((one_side_sign, 10.5, 6.8, 30.0, 15.0),)
                )
                for s_sign, r_len, r_thk, t_len, t_thk in side_specs:
                    u_diag = (s_sign * 0.72 * u_side + 0.69 * u_up).astype(np.float32)
                    u_perp = np.array([-u_diag[1], u_diag[0]], dtype=np.float32)
                    diag_p = dx_c * float(u_diag[0]) + dy_c * float(u_diag[1])
                    perp_p = dx_c * float(u_perp[0]) + dy_c * float(u_perp[1])
                    ray_m = hair_center_ok & (np.abs(perp_p) <= 16.0 * sc_k) & (diag_p > 10.0 * sc_k)
                    r_edge = float(np.clip(np.percentile(diag_p[ray_m], 94), 38.0 * sc_k, 74.0 * sc_k)) if np.any(ray_m) else 52.0 * sc_k
                    u_t = (s_sign * 0.85 * u_side + 0.52 * u_up).astype(np.float32)
                    v_t = np.array([-u_t[1], u_t[0]], dtype=np.float32)
                    r_pos = crown_c + (r_edge - 3.0 * sc_k) * u_diag
                    c_pos = crown_c + (r_edge + 14.0 * sc_k) * u_diag
                    tuft_e = _ellipse_mask((size, size), c_pos, u_t, v_t, t_len * sc_k, t_thk * sc_k)
                    tie_e = _ellipse_mask((size, size), r_pos, u_t, v_t, r_len * sc_k, r_thk * sc_k)
                    if np.any(hair_raw & (cv2.dilate(tie_e.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)):
                        tuft_parts.append(tuft_e)
                        if any(k in hp_low for k in ("ribbon", "bow", "scrunchie", "hair tie")) or is_one_side_up:
                            tie_parts.append(tie_e)
                if tuft_parts:
                    raw_tuft = tuft_parts[0] if len(tuft_parts) == 1 else (tuft_parts[0] | tuft_parts[1])
                    twin_tuft_mask = raw_tuft & head_band & (~body_solid)
                    hair_exp |= twin_tuft_mask
                hair_exp[head_band & (up_proj > crown_d + 48.0 * sc_k)] = False
                hair_exp[head_band & (np.abs(side_proj) <= 22.0 * sc_k) & (up_proj > crown_d + 16.0 * sc_k)] = False
                if tie_parts:
                    raw_tie = tie_parts[0] if len(tie_parts) == 1 else (tie_parts[0] | tie_parts[1])
                    twin_tie_mask = raw_tie & (~skin_raw) & (~body_solid)
                    hair_exp |= twin_tie_mask
        if is_one_side_up and (active_one_side_sign is not None) and not (orig_hair_part or hair_part or hair_sub):
            untied_side = (active_one_side_sign * side_proj) < -4.0 * sc_k
            crown_lock |= hair_raw_edge & head_band & untied_side & (up_proj >= crown_d - 42.0 * sc_k)
            untied_tight = cv2.dilate(hair_clean.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_ks(25), _ks(25))), iterations=1) > 0
            hair_exp[head_band & untied_side] = untied_tight[head_band & untied_side]
            front_cap = (active_one_side_sign * side_proj) <= 10.0 * sc_k
            hair_exp[head_band & front_cap & (up_proj > crown_d + 12.0 * sc_k)] = False

    gloves_raw = _filter_min_area(match_colors(mat_work, [GLOVE_MAIN_RGB, GLOVE_CUFF_RGB]), 80)
    # Tight 9px shield protects glove outlines without carving an 18px empty-air notch out of nearby hair (e.g. win-4)
    glove_shield = cv2.dilate(gloves_raw.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_ks(9), _ks(9))), iterations=1) > 0

    hair_region = hair_clean | (hair_exp & (~body_solid) & (~glove_shield))
    # Never let dilated hair jump across torso/shoulder into armpit/chest gaps
    n_hc, hc_lbl = cv2.connectedComponents(hair_region.astype(np.uint8))
    touch_ids = set(np.unique(hc_lbl[hair_clean])) - {0}
    inpaint_mask = np.isin(hc_lbl, list(touch_ids)) if touch_ids else hair_clean.copy()
    hair_inpaint_only = inpaint_mask.copy()

    # Shaded hair base: extend tint slightly past hair border so GaussianBlur(7,7) transition never bleeds 255 white into hair/tie joints
    gray_work = cv2.cvtColor(rgb_work, cv2.COLOR_RGB2GRAY)
    hair_tint = (cv2.dilate(hair_raw.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (~skin_raw) & (~gloves_raw) & (~match_colors(mat_work, [EYE_RGB]))
    hair_rgb = _infer_hair_rgb(hair_prompt)
    if hair_rgb is not None:
        base_for_inpaint = recolor_part(rgb_work, hair_tint, hair_rgb)
    else:
        bright_hair = not any(k in hp_low for k in ("black", "dark", "navy", "brown", "brunette"))
        silv = np.clip(gray_work.astype(np.float32) * 0.72 + (80.0 if bright_hair else 25.0), 20, 248).astype(np.uint8)
        base_for_inpaint = rgb_work.copy()
        base_for_inpaint[hair_tint] = np.stack([silv] * 3, axis=-1)[hair_tint]
    tie_col_name = _extract_tie_color(hair_prompt)
    tie_rgb = CLOTH_COLOR_ALIASES.get(tie_col_name) if tie_col_name else None
    if has_seed_ties and tie_rgb is not None:
        base_for_inpaint = recolor_part(base_for_inpaint, match_colors(mat_work, [HAIR_TIE_RGB]), tie_rgb)
    if np.any(twin_tuft_mask):
        # Softly seed hair & feathered tie colors inside guides without stamping hard circular borders
        tuft_col = np.array(hair_rgb, dtype=np.uint8) if hair_rgb is not None else np.median(base_for_inpaint[hair_raw], axis=0).astype(np.uint8)
        fill_t = twin_tuft_mask & (~hair_raw) & (~skin_raw) & (~gloves_raw)
        base_for_inpaint[fill_t] = tuft_col
        if np.any(twin_tie_mask):
            eff_tie = np.array(tie_rgb or _infer_secondary_color(hp_low, tuple(int(v) for v in tuft_col)) or (238, 238, 240), dtype=np.float32)
            tie_w = cv2.GaussianBlur(np.where(twin_tie_mask, 1.0, 0.0).astype(np.float32), (7, 7), 0)[:, :, None]
            base_for_inpaint = np.clip(base_for_inpaint.astype(np.float32) * (1.0 - tie_w) + eff_tie[None, None, :] * tie_w, 0, 255).astype(np.uint8)

    # Preserve interior bang strand Canny near face skin unless prompt asks for a different bang/forehead silhouette
    canny_edges = cv2.Canny(gray_work, 80, 180)
    keep_bangs = not (
        is_twin_tails
        or forehead_open
        or _has_textured_hair_prompt(hp_low)
        or any(k in hp_low for k in ("blunt", "hime", "drill", "side up", "side-up", "side-swept", "parted"))
    )
    face_bangs = (
        (cv2.erode(hair_raw.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        & (cv2.dilate(skin_raw.astype(np.uint8), np.ones((_ks(65), _ks(65)), np.uint8)) > 0)
        if keep_bangs
        else np.zeros_like(hair_raw)
    )
    eye_raw_m = match_colors(mat_work, [EYE_RGB])
    forehead_bang_unlock = np.zeros_like(hair_raw)
    forehead_skin_hint = np.median(rgb_work[skin_raw], axis=0).astype(np.float32) if np.any(skin_raw) else np.array([242.0, 198.0, 174.0], dtype=np.float32)
    if (not fh_base_applied) and any(k in hp_low for k in ("blunt", "hime")):
        bang_unlock = cv2.dilate(skin_raw.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
        if np.any(eye_raw_m):
            bang_unlock &= (cv2.dilate(eye_raw_m.astype(np.uint8), np.ones((95, 95), np.uint8)) > 0)
        forehead_bang_unlock = (cv2.dilate(hair_clean.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1) > 0) & bang_unlock & (~eye_protect)
    if seed_hair_match:
        # Preserve tied/silhouette seed Canny; unlock bangs only when blunt/hime requested
        canny_erase = forehead_bang_unlock.copy()
    else:
        erase_dil = cv2.dilate(hair_clean.astype(np.uint8), np.ones((_ks(9), _ks(9)), np.uint8), iterations=1) > 0
        if is_tied_up and (head_info is not None):
            # Wipe outer anti-aliased dome outline on upper temple shoulders so twin/side pigtails flare cleanly
            temple_dil = (cv2.dilate(hair_clean.astype(np.uint8), np.ones((_ks(17), _ks(17)), np.uint8), iterations=1) > 0) & head_zone_135 & (up_proj >= crown_d - 46.0 * sc_k)
            if is_one_side_up and (active_one_side_sign is not None):
                temple_dil &= (active_one_side_sign * side_proj) >= -4.0 * sc_k
            erase_dil |= temple_dil
        canny_erase = erase_dil & (~eye_protect) & (~face_bangs) & (~crown_lock)
        if has_seed_ties and (is_one_side_up or tie_rgb is not None):
            # Preserve seed tie contours so IP-Adapter cannot drift or duplicate the tie onto the opposite temple
            canny_erase &= ~(cv2.dilate(tie_raw.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        if long_tail_match:
            # Keep crisp silhouette contours of distant whipped/flowing tail hair outside the skull zone
            tail_outer_edge = (hair_raw & (~(cv2.erode(hair_raw.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0))) & (~head_zone_135)
            canny_erase &= (~tail_outer_edge)

    eye_box_protect = (cv2.dilate(match_colors(mat_work, [EYE_RGB]).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (~hair_raw)
    bare_body_mask = np.zeros_like(hair_raw)
    bra_full = np.zeros_like(hair_raw)
    if topless and np.any(bra_raw):
        bra_shield = gloves_raw | boots_raw | eye_box_protect | (np.zeros_like(hair_raw) if skirt else shorts_raw)
        # MORPH_CLOSE captures internal mat==(0,0,0) seam/outline pixels inside the bra
        bra_full = (cv2.morphologyEx(bra_raw.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((_ks(11), _ks(11)), np.uint8)) > 0) & (~bra_shield)
        bra_zone = (
            (cv2.dilate(bra_full.astype(np.uint8), np.ones((_ks(15), _ks(15)), np.uint8)) > 0)
            & (~bra_shield)
            & (cv2.dilate(opaque.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        )
        inpaint_mask |= bra_zone
        bare_body_mask |= bra_zone
        bra_clean_m = bra_full | ((cv2.dilate(bra_full.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (~skin_raw) & (~hair_raw) & (~bra_shield))
        skin_med = np.median(base_for_inpaint[skin_raw], axis=0).astype(np.uint8) if np.any(skin_raw) else np.array([242, 198, 174], dtype=np.uint8)
        bra_halo = cv2.dilate(bra_clean_m.astype(np.uint8), np.ones((_ks(15), _ks(15)), np.uint8)) > 0
        telea_src = base_for_inpaint.copy()
        telea_src[bra_halo & (~skin_raw)] = skin_med
        telea_out = cv2.inpaint(telea_src, bra_clean_m.astype(np.uint8) * 255, 11, cv2.INPAINT_TELEA)
        base_for_inpaint[bra_clean_m] = telea_out[bra_clean_m]
        canny_erase |= cv2.dilate(bra_full.astype(np.uint8), np.ones((_ks(17), _ks(17)), np.uint8)) > 0

    skirt_mask = np.zeros_like(hair_raw)
    if skirt:
        k_sk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_ks(31), _ks(31)))
        shorts_exp = cv2.dilate(shorts_raw.astype(np.uint8), k_sk, iterations=1) > 0
        kd_h, kd_w = _ks(37), _ks(23)
        k_down = np.zeros((kd_h, kd_w), np.uint8)
        k_down[kd_h // 2 :, :] = 1
        shorts_exp |= cv2.dilate(shorts_raw.astype(np.uint8), k_down, iterations=1) > 0

        waistband_keep, wb_plane = _compute_waistband_mask(mat_work)
        # Exclude stray crotch/drawstring pixels inside shorts_raw from punching holes inside skirt_mask
        skirt_skin_guard = _filter_min_area(skin_raw & wb_plane & (cv2.dilate(shorts_raw.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0), 80)
        upper_protect = bra_raw | boots_raw | gloves_raw | skirt_skin_guard
        upper_protect = cv2.dilate(upper_protect.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1) > 0
        skirt_mask = (shorts_raw | shorts_exp) & (~upper_protect)
        inpaint_mask |= skirt_mask
        lower_shorts = shorts_raw & (~waistband_keep) & (~upper_protect)
        fill_col = shorts_rgb if shorts_rgb is not None else skirt_rgb
        # Close shorts + outer slit notches so no original slit outline leaks into skirt base
        closed_sk = cv2.morphologyEx(lower_shorts.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((_ks(21), _ks(55)), np.uint8)) > 0
        slit_dil = cv2.dilate(lower_shorts.astype(np.uint8), np.ones((_ks(9), _ks(9)), np.uint8)) > 0
        thigh_below = skin_raw & (~wb_plane) & (cv2.dilate(lower_shorts.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
        skirt_paint = (lower_shorts | ((closed_sk | slit_dil) & (~thigh_below))) & (~upper_protect)
        if np.any(skirt_paint):
            soft_shade = cv2.GaussianBlur(base_for_inpaint.astype(np.float32), (25, 25), 0)
            s_lum = (0.299 * soft_shade[:, :, 0] + 0.587 * soft_shade[:, :, 1] + 0.114 * soft_shade[:, :, 2]) / 255.0
            rel_s = np.clip(0.84 + 0.22 * (s_lum - float(np.median(s_lum[skirt_paint]))), 0.72, 1.04)
            col_arr = np.clip(np.array(fill_col, dtype=np.float32)[None, None, :] * rel_s[:, :, None], 0, 255).astype(np.uint8)
            base_for_inpaint[skirt_paint] = col_arr[skirt_paint]
            if trim_rgb is not None:
                er_sk = cv2.erode(skirt_paint.astype(np.uint8), np.ones((9, 1), np.uint8)) > 0
                hem_edge = skirt_paint & (~er_sk)
                sy_all = np.where(skirt_paint)[0]
                if len(sy_all):
                    mid_y = int(sy_all.min()) + int((int(sy_all.max()) - int(sy_all.min())) * 0.68)
                    hem_edge[:mid_y, :] = False
                base_for_inpaint[hem_edge] = trim_rgb
        # Keep waistband Canny structure intact; erase all lower shorts/inseam/slit Canny inside skirt area
        canny_erase |= (cv2.dilate(lower_shorts.astype(np.uint8), np.ones((_ks(15), _ks(15)), np.uint8), iterations=1) > 0)
    else:
        skirt_paint = np.zeros_like(hair_raw)
        waistband_keep = np.zeros_like(hair_raw)

    if np.any(twin_tie_mask):
        canny_erase |= cv2.dilate(twin_tie_mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    canny_edges[canny_erase] = 0
    canny_rgb = np.stack([canny_edges] * 3, axis=-1)
    skin_core = (cv2.erode(skin_raw.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (~hair_clean) & (~bare_body_mask)
    thigh_protect = skin_core & (~skirt_mask) & (~forehead_bang_unlock)
    inpaint_mask = (inpaint_mask & ((~eye_protect) | bare_body_mask)) & (~eye_box_protect) & (~thigh_protect)
    soft_mask = cv2.GaussianBlur(np.where(inpaint_mask, 255, 0).astype(np.uint8), (9, 9), 0)
    # Keep 100% denoise inside narrow hair strands, skirt & bare-body zones, keeping a tight 5px ramp along eye_box_protect seams
    eye_seam = cv2.dilate(eye_box_protect.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if seed_hair_match:
        # Moderate (~0.58) effective hair denoise keeps animated seed ponytail/bangs locked while finishing anime shading
        hair_soft_val = 165
        hair_mask_only = inpaint_mask & (~skirt_mask) & (~bare_body_mask)
        soft_mask[hair_mask_only] = np.minimum(soft_mask[hair_mask_only], hair_soft_val)
        soft_mask[hair_clean & (~eye_seam)] = hair_soft_val
    else:
        soft_mask[hair_clean & (~eye_seam)] = 255
        if np.any(twin_tie_mask):
            soft_mask[twin_tie_mask & (~eye_seam) & (~gloves_raw)] = 255
        if has_seed_ties and (is_one_side_up or tie_rgb is not None):
            tie_lock = tie_raw & (~eye_seam) & (~gloves_raw)
            soft_mask[tie_lock] = np.minimum(soft_mask[tie_lock], 115)
    if np.any(skirt_paint):
        soft_mask[(cv2.erode(skirt_paint.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (~eye_seam) & (~gloves_raw)] = 245
    if skirt and np.any(waistband_keep):
        # Lock recolored waistband hue/geometry so IP-Adapter cannot flip waistband color across frames
        wb_lock = waistband_keep & (~eye_seam) & (~gloves_raw)
        soft_mask[wb_lock] = np.minimum(soft_mask[wb_lock], 115)
    if topless and np.any(bra_full):
        soft_mask[bra_full & (~gloves_raw)] = 255
    soft_mask[thigh_protect | eye_box_protect | gloves_raw] = 0

    base_fn = f"{work_prefix}_{stem}_base.png"
    mask_fn = f"{work_prefix}_{stem}_mask.png"
    canny_fn = f"{work_prefix}_{stem}_canny.png"
    Image.fromarray(base_for_inpaint).save(os.path.join(COMFY_INPUT, base_fn))
    Image.fromarray(soft_mask, mode="L").save(os.path.join(COMFY_INPUT, mask_fn))
    Image.fromarray(canny_rgb).save(os.path.join(COMFY_INPUT, canny_fn))

    if head_info is not None and (not seed_hair_match):
        tie_guard_zone = (dist2_crown <= ((105.0 * sc_k) ** 2)) & (up_proj >= crown_d - 42.0 * sc_k)
        if np.any(twin_tie_mask):
            tie_guard_zone |= cv2.dilate(twin_tie_mask.astype(np.uint8), np.ones((_ks(41), _ks(41)), np.uint8)) > 0
    else:
        tie_guard_zone = np.zeros_like(hair_raw)
    ctx = {
        "orig_1254": orig_1254,
        "mat_1254": mat_1254,
        "inpaint_mask_768": inpaint_mask,
        "skull_zone_768": tie_guard_zone,
        "protect_white_hair": bool(re.search(r"\b(white|silver|platinum|ash|grey|gray)\s+hair\b", hp_low)),
        "has_eyes": has_open_eye,
        "seed_hair_match": seed_hair_match,
    }
    if split_passes:
        hair_only = hair_clean & (~eye_box_protect) & (~gloves_raw) & (~bra_raw) & (~shorts_raw) & (~boots_raw)
        hair_rim_mat0 = (cv2.dilate(hair_only.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (mat_work.sum(axis=-1) == 0) & (rgba_work[:, :, 3] > 60) & (~eye_raw_m) & (~gloves_raw) & (~bra_raw)
        blue_or_bright_rim = hair_rim_mat0 & (((rgb_work[:, :, 2].astype(np.int16) - rgb_work[:, :, 0].astype(np.int16)) >= 12) | (rgb_work.min(axis=-1) >= 180))
        neck_overlap = (hair_only | blue_or_bright_rim) & (cv2.dilate((skin_raw | bra_raw).astype(np.uint8), np.ones((21, 21), np.uint8)) > 0)
        p1_base = base_for_inpaint.copy()
        # Restore body pixels over hair_tint, wipe exterior hair to studio white, and TELEA-fill hair over skin/neck
        restore_non_hair = hair_tint & (~hair_only)
        p1_base[restore_non_hair] = rgb_work[restore_non_hair]
        if topless and np.any(bra_clean_m):
            p1_base[bra_clean_m & restore_non_hair] = telea_out[bra_clean_m & restore_non_hair]
        p1_wipe = hair_only | ((twin_tuft_mask | twin_tie_mask) & (~skin_raw) & (~gloves_raw) & (~eye_box_protect))
        p1_base[p1_wipe & (~neck_overlap)] = 255
        if np.any(neck_overlap):
            skin_src = p1_base.copy()
            skin_halo = cv2.dilate(neck_overlap.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            skin_med_p1 = np.median(p1_base[skin_raw], axis=0).astype(np.uint8) if np.any(skin_raw) else np.array([242, 198, 174], dtype=np.uint8)
            skin_src[skin_halo & (~skin_raw) & (~bra_raw)] = skin_med_p1
            neck_fill = cv2.inpaint(skin_src, neck_overlap.astype(np.uint8) * 255, 11, cv2.INPAINT_TELEA)
            p1_base[neck_overlap] = neck_fill[neck_overlap]
        body_inpaint = bare_body_mask | skirt_mask
        on_upper_head = np.zeros_like(hair_raw)
        if head_info is not None:
            yy_h, xx_h = np.mgrid[0:size, 0:size].astype(np.float32)
            dx_h = xx_h - float(head_info["sc"][0])
            dy_h = yy_h - float(head_info["sc"][1])
            on_upper_head = ((dx_h * dx_h + dy_h * dy_h) <= 95.0 ** 2) & ((dx_h * float(head_info["u_up"][0]) + dy_h * float(head_info["u_up"][1])) >= -25.0)
        if topless and np.any(neck_overlap):
            body_inpaint = body_inpaint | (cv2.dilate(neck_overlap.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (~eye_box_protect) & (~gloves_raw) & (~on_upper_head)
        if np.any(blue_or_bright_rim & neck_overlap):
            body_inpaint = body_inpaint | (cv2.dilate((blue_or_bright_rim & neck_overlap).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (~eye_box_protect) & (~gloves_raw) & (~on_upper_head)
        p1_inpaint = body_inpaint & ((~eye_protect) | bare_body_mask) & (~eye_box_protect) & (~thigh_protect)
        p1_soft = cv2.GaussianBlur(np.where(p1_inpaint, 255, 0).astype(np.uint8), (9, 9), 0)
        if np.any(skirt_paint):
            p1_soft[(cv2.erode(skirt_paint.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (~eye_seam) & (~gloves_raw)] = 245
        if skirt and np.any(waistband_keep):
            wb_l = waistband_keep & (~eye_seam) & (~gloves_raw)
            p1_soft[wb_l] = np.minimum(p1_soft[wb_l], 115)
        if topless and np.any(bra_full):
            p1_soft[bra_full & (~gloves_raw)] = 255
        p1_soft[(thigh_protect | eye_box_protect | gloves_raw | p1_wipe) & (~body_inpaint)] = 0
        p1_soft[eye_box_protect | gloves_raw | thigh_protect] = 0

        p1_canny = cv2.Canny(cv2.cvtColor(p1_base, cv2.COLOR_RGB2GRAY), 80, 180)
        p1_canny_erase = (cv2.dilate(p1_wipe.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (~eye_protect)
        if forehead_open and np.any(forehead_bang_unlock):
            p1_canny_erase |= forehead_bang_unlock
        if skirt and np.any(lower_shorts):
            p1_canny_erase |= (cv2.dilate(lower_shorts.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0)
        if topless and np.any(bra_full):
            p1_canny_erase |= cv2.dilate(bra_full.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
        p1_canny[p1_canny_erase] = 0

        def _chroma_masks(h_m: np.ndarray, t_m: np.ndarray, valid_m: np.ndarray):
            t_guard = cv2.dilate(t_m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            skin_guard = cv2.dilate(skin_raw.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            cm = (cv2.dilate(h_m.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & valid_m & (~t_guard) & (~skin_guard) & (~gloves_raw) & (~eye_box_protect) if hair_rgb is not None else np.zeros_like(h_m)
            cs = h_m & (~t_guard) if hair_rgb is not None else np.zeros_like(h_m)
            t_core = t_m & valid_m & (~skin_guard) & (~gloves_raw) & (~eye_box_protect)
            tm = t_core if tie_rgb is not None else np.zeros_like(h_m)
            ts = (t_m & (~(cv2.dilate(h_m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))) if tie_rgb is not None else np.zeros_like(h_m)
            return cm, cs, tm, (ts if np.any(ts) else (t_m if tie_rgb is not None else np.zeros_like(h_m)))

        if hair_part or hair_sub:
            under_layers: list[tuple[np.ndarray, np.ndarray]] = []
            over_layers: list[tuple[np.ndarray, np.ndarray]] = []
            oeb_over_1024 = np.zeros((size, size), dtype=bool)
            anc_data_sub: dict | None = None
            for sub_item in [s.strip() for s in (hair_sub or "").split(",") if s.strip()]:
                cand_sub = sub_item if os.path.isdir(sub_item) else os.path.join(SEED_ROOT, "_sub_parts", sub_item)
                if os.path.isfile(os.path.join(cand_sub, "meta.json")):
                    if anc_data_sub is None:
                        anc_data_sub, _ = load_or_init_anchors(style)
                    stamped_pair = stamp_lr_sub_zorder(
                        load_standalone_sub_pack(cand_sub), anc_data_sub["frames"][frame], orig_1254, mat_1254, frame=frame,
                    )
                    ur, um = stamped_pair[0]
                    orr, om = stamped_pair[1]
                    if np.any(ur[:, :, 3] > 90):
                        under_layers.append((
                            np.asarray(Image.fromarray(ur, "RGBA").resize((size, size), Image.Resampling.LANCZOS)),
                            np.asarray(Image.fromarray(um, "RGB").resize((size, size), Image.Resampling.NEAREST)),
                        ))
                    if np.any(orr[:, :, 3] > 90):
                        o_r_rs = np.asarray(Image.fromarray(orr, "RGBA").resize((size, size), Image.Resampling.LANCZOS))
                        o_m_rs = np.asarray(Image.fromarray(om, "RGB").resize((size, size), Image.Resampling.NEAREST))
                        over_layers.append((o_r_rs, o_m_rs))
                        if "one_eye_bangs" in sub_item:
                            oeb_over_1024 |= match_colors(o_m_rs, [HAIR_RGB, HAIR_TIE_RGB]) & (o_r_rs[:, :, 3] > 90)
                else:
                    sub_dir = sub_item if os.path.isdir(sub_item) else os.path.join(SEED_ROOT, "_hair_parts", sub_item)
                    u_r = os.path.join(sub_dir, f"hair-sub_under-{frame}.png")
                    u_m = os.path.join(sub_dir, f"hair-sub_under-{frame}-material.png")
                    if os.path.isfile(u_r) and os.path.isfile(u_m):
                        with Image.open(u_r) as im_ur, Image.open(u_m) as im_um:
                            under_layers.append((
                                np.asarray(im_ur.convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)),
                                np.asarray(im_um.convert("RGB").resize((size, size), Image.Resampling.NEAREST)),
                            ))
                    hs_rgba_p, hs_mat_p = _resolve_hair_part_files(sub_item, frame)
                    with Image.open(hs_rgba_p) as im_sr, Image.open(hs_mat_p) as im_sm:
                        pair = (
                            np.asarray(im_sr.convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)),
                            np.asarray(im_sm.convert("RGB").resize((size, size), Image.Resampling.NEAREST)),
                        )
                        if _is_under_sub_part(sub_item):
                            under_layers.append(pair)
                        else:
                            over_layers.append(pair)
                            if sub_item == "bangs_one_eye":
                                oeb_over_1024 |= match_colors(pair[1], [HAIR_RGB, HAIR_TIE_RGB]) & (pair[0][:, :, 3] > 90)
            base_layers: list[tuple[np.ndarray, np.ndarray]] = []
            back_names = _split_part_tokens(hair_part)
            if back_names:
                for bp_name in back_names:
                    hp_rgba_p, hp_mat_p = _resolve_hair_part_files(bp_name, frame)
                    with Image.open(hp_rgba_p) as im_hr, Image.open(hp_mat_p) as im_hm:
                        base_layers.append((
                            np.asarray(im_hr.convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)),
                            np.asarray(im_hm.convert("RGB").resize((size, size), Image.Resampling.NEAREST)),
                        ))
            else:
                base_h_mask = match_colors(mat_work, [HAIR_RGB, HAIR_TIE_RGB])
                base_h_rgba = np.where(base_h_mask[:, :, None], rgba_work, 0)
                base_h_mat = np.where(base_h_mask[:, :, None], mat_work, 0)
                base_layers.append((base_h_rgba, base_h_mat))
            layers = under_layers + base_layers + over_layers
            part_rgba_1024 = np.zeros((size, size, 4), dtype=np.uint8)
            part_mat_1024 = np.zeros((size, size, 3), dtype=np.uint8)
            for lay_rgba, lay_mat in layers:
                lay_keep = match_colors(lay_mat, [HAIR_RGB, HAIR_TIE_RGB]) & (lay_rgba[:, :, 3] > 90)
                part_rgba_1024[lay_keep] = lay_rgba[lay_keep]
                part_mat_1024[lay_keep] = lay_mat[lay_keep]
            has_bun_sub = any(k in (hair_sub or "") for k in ("twin_bun", "top_bun", "hime_locks", "one_eye_bangs", "bangs_one_eye", "headband"))
            bun_seam_erase = np.zeros((size, size), dtype=bool)
            eye_cover_unlock = np.zeros((size, size), dtype=bool)
            over_h_only = np.zeros((size, size), dtype=bool)
            if has_bun_sub and over_layers and base_layers:
                base_h_only = match_colors(base_layers[0][1], [HAIR_RGB]) & (base_layers[0][0][:, :, 3] > 90)
                for sr, sm in over_layers:
                    over_h_only |= match_colors(sm, [HAIR_RGB, HAIR_TIE_RGB]) & (sr[:, :, 3] > 90)
                # Unlock only the razor-thin interior junction of the near sub-part while keeping outer sky & fold Canny intact
                vis_base = base_h_only & (~over_h_only)
                sky_near = cv2.dilate((~base_h_only & ~over_h_only).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                bun_seam_erase = (
                    (cv2.dilate(over_h_only.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
                    & (cv2.dilate(vis_base.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
                    & (~sky_near)
                )
                if np.any(oeb_over_1024):
                    if has_open_eye and np.any(eye_raw_m):
                        # Unlock the entire eye component touched by one_eye_bangs so no half-eyeball/sclera remains visible
                        n_eb, eb_lbl = cv2.connectedComponents(eye_box_protect.astype(np.uint8))
                        hit_ids = set(np.unique(eb_lbl[oeb_over_1024])) - {0}
                        eye_cover_unlock = (np.isin(eb_lbl, list(hit_ids)) if hit_ids else np.zeros_like(eye_box_protect)) | oeb_over_1024
                    else:
                        # Closed-eye frames: keep opaque hair curtain intact without unlocking closed lashes into white gaps
                        eye_cover_unlock = oeb_over_1024.copy()
            cov_eye_inpaint = np.zeros_like(eye_box_protect)
            if np.any(eye_cover_unlock):
                eye_box_protect = eye_box_protect & (~eye_cover_unlock)
                eye_seam = eye_seam & (~eye_cover_unlock)
                ctx["has_eyes"] = bool(np.any(eye_box_protect & eye_raw_m))
                if has_open_eye and np.any(eye_raw_m):
                    # Wipe sclera/iris AND adjacent dark upper eyelash lines in Pass 1 so no ghost eye renders under the curtain
                    eye_hit_dil = cv2.dilate((eye_cover_unlock & eye_raw_m).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
                    lash_px = (cv2.dilate((eye_cover_unlock & eye_raw_m).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & (rgb_work.max(axis=-1) < 125) & (~hair_raw) & (~gloves_raw) & (~eye_box_protect)
                    cov_eye_px = (eye_cover_unlock & (cv2.dilate(eye_raw_m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)) | eye_hit_dil | lash_px
                    cov_eye_px &= (~eye_box_protect) & (~gloves_raw) & (~hair_raw)
                    if np.any(cov_eye_px):
                        p1_base[cov_eye_px] = np.clip(forehead_skin_hint, 0, 255).astype(np.uint8)
                        cov_eye_inpaint = (cv2.dilate(cov_eye_px.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (~gloves_raw) & (~eye_box_protect)
                        p1_inpaint = p1_inpaint | cov_eye_inpaint
                        p1_soft = np.maximum(p1_soft, cv2.GaussianBlur(np.where(cov_eye_inpaint, 255, 0).astype(np.uint8), (9, 9), 0))
                        p1_canny[cv2.dilate(cov_eye_px.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0] = 0
                ctx["eye_cover_unlock_1254"] = np.asarray(
                    Image.fromarray(np.where(eye_cover_unlock, 255, 0).astype(np.uint8), mode="L").resize((orig_1254.shape[1], orig_1254.shape[0]), Image.Resampling.NEAREST)
                ) > 127
            part_hair_raw = match_colors(part_mat_1024, [HAIR_RGB, HAIR_TIE_RGB]) & (part_rgba_1024[:, :, 3] > 90)
            head_bang_allow = cv2.dilate(hair_clean.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
            if np.any(over_h_only) and any(k in (hair_sub or "") for k in ("hime_locks", "one_eye_bangs", "bangs_one_eye")):
                # Let foreground hime sidelocks / eye-covering bangs drape naturally over cheek/eye, staying behind shoulders in prone frames
                is_prone_sub = select_sub_pose_group(frame, float(anc_data_sub["frames"][frame].get("ang", 0.0)) if anc_data_sub else 0.0) == "prone"
                if any(k in (hair_sub or "") for k in ("one_eye_bangs", "bangs_one_eye")) or not is_prone_sub:
                    head_face_zone = cv2.dilate((hair_clean | eye_protect).astype(np.uint8), np.ones((105, 105), np.uint8)) > 0
                    head_bang_allow |= (over_h_only & head_face_zone)
            if np.any(eye_cover_unlock):
                head_bang_allow |= eye_cover_unlock
            part_hair_clean = part_hair_raw & (~eye_box_protect) & (~gloves_raw) & (~(body_solid & (~head_bang_allow)))
            part_exp = cv2.dilate(part_hair_clean.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 0
            part_region = part_hair_clean | (part_exp & (~body_solid) & (~glove_shield))
            p2_thigh_prot = thigh_protect
            if np.any(oeb_over_1024) or np.any(over_h_only):
                skin_allow_p2 = np.zeros_like(thigh_protect)
                if np.any(oeb_over_1024):
                    skin_allow_p2 |= (cv2.dilate(oeb_over_1024.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) | eye_cover_unlock
                if np.any(over_h_only):
                    # Allow bangs_one_eye/hime_locks overlapping the hairline while keeping bare face skin locked
                    skin_allow_p2 |= (over_h_only & head_bang_allow)
                p2_thigh_prot = thigh_protect & (~skin_allow_p2)
            p2_inpaint = part_region & (~eye_box_protect) & (~p2_thigh_prot) & (~gloves_raw) & (~(body_inpaint & (~part_hair_clean)))
            ctx["inpaint_mask_768"] = inpaint_mask | (part_region & (~eye_box_protect) & (~p2_thigh_prot) & (~gloves_raw)) | cov_eye_inpaint
            ctx["seed_hair_match"] = False

            part_white_bg = Image.new("RGBA", (size, size), (255, 255, 255, 255))
            part_rgba_masked = part_rgba_1024.copy()
            part_rgba_masked[~part_hair_clean] = 0
            part_white_bg.alpha_composite(Image.fromarray(part_rgba_masked, mode="RGBA"))
            part_rgb = np.asarray(part_white_bg.convert("RGB"))
            part_canny = cv2.Canny(cv2.cvtColor(part_rgb, cv2.COLOR_RGB2GRAY), 80, 180)
            part_canny[~(cv2.dilate(part_hair_clean.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)] = 0
            if np.any(bun_seam_erase):
                part_canny[bun_seam_erase] = 0

            part_tint_mask = match_colors(part_mat_1024, [HAIR_RGB]) & part_hair_clean
            if hair_rgb is not None:
                # Cap white specular lift on dark hair parts so bright Stage A cyan tips stay rich instead of turning pink/orange
                sp_cap = 0.10 if (0.299 * hair_rgb[0] + 0.587 * hair_rgb[1] + 0.114 * hair_rgb[2]) < 105 else None
                p2_seed_rgb = recolor_part(part_rgb, part_tint_mask, hair_rgb, spec_strength=sp_cap)
            else:
                p2_gray = cv2.cvtColor(part_rgb, cv2.COLOR_RGB2GRAY)
                bright_h = not any(k in hp_low for k in ("black", "dark", "navy", "brown", "brunette"))
                silv_h = np.clip(p2_gray.astype(np.float32) * 0.72 + (80.0 if bright_h else 25.0), 20, 248).astype(np.uint8)
                p2_seed_rgb = part_rgb.copy()
                p2_seed_rgb[part_tint_mask] = np.stack([silv_h] * 3, axis=-1)[part_tint_mask]
            # Fill narrow enclosed hair/floor-wave pockets (e.g. very_long backfall-4) with shaded hair instead of blinding white
            closed_hp = cv2.morphologyEx(part_hair_clean.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((27, 27), np.uint8)) > 0
            hair_pocket = closed_hp & (~part_hair_clean) & (~skin_raw) & (~body_solid) & (~eye_box_protect) & (~gloves_raw)
            if np.any(hair_pocket):
                pocket_col = (
                    np.clip(np.array(hair_rgb, dtype=np.float32) * 0.72, 12, 220).astype(np.uint8)
                    if hair_rgb is not None
                    else (np.median(p2_seed_rgb[part_tint_mask], axis=0).astype(np.uint8) if np.any(part_tint_mask) else np.array([36, 36, 40], dtype=np.uint8))
                )
                p2_seed_rgb[hair_pocket] = pocket_col
            if tie_rgb is not None:
                p2_seed_rgb = recolor_part(p2_seed_rgb, match_colors(part_mat_1024, [HAIR_TIE_RGB]) & part_hair_clean, tie_rgb)

            # Full mask/denoise repaints cut-and-paste hair parts without 8x8 VAE latent ghosting
            p2_val = 255
            p2_soft = cv2.GaussianBlur(np.where(p2_inpaint, 255, 0).astype(np.uint8), (9, 9), 0)
            p2_soft[part_hair_clean & (~eye_seam) & (~gloves_raw)] = p2_val
            p2_soft[eye_box_protect | p2_thigh_prot | gloves_raw | (body_inpaint & (~part_hair_clean))] = 0
            if np.any(oeb_over_1024):
                p2_soft[part_hair_clean & oeb_over_1024 & (~eye_box_protect) & (~gloves_raw)] = p2_val
            # Never paste white (255,255,255) part_white_bg halo pixels over pass1_rgb; keep actual hair + pockets only
            p2_hair_patch = (part_hair_clean | hair_pocket) & p2_inpaint
            p2_canny_src = part_canny
            p2_hair_zone_out = part_region
            tie_raw_part = match_colors(part_mat_1024, [HAIR_TIE_RGB]) & part_hair_clean
            is_multi_hp = any(k in hp_low for k in MULTI_HAIR_KEYS)
            p2_chroma_mask, p2_chroma_seed, p2_tie_chroma_mask, p2_tie_chroma_seed = _chroma_masks(part_tint_mask, tie_raw_part, p2_inpaint)
            if is_multi_hp:
                p2_chroma_mask = np.zeros_like(p2_chroma_mask)
        else:
            p2_inpaint = hair_inpaint_only & (~eye_box_protect) & (~thigh_protect) & (~gloves_raw) & (~(body_inpaint & (~hair_clean)))
            p2_soft = cv2.GaussianBlur(np.where(p2_inpaint, 255, 0).astype(np.uint8), (9, 9), 0)
            if seed_hair_match:
                bright_target = hair_rgb is not None and float(np.mean(hair_rgb)) >= 165.0
                hair_soft_p2 = 235 if bright_target else (205 if hair_rgb is not None else 165)
                p2_soft[p2_inpaint] = np.minimum(p2_soft[p2_inpaint], hair_soft_p2)
                p2_soft[hair_clean & (~eye_seam) & (~gloves_raw)] = hair_soft_p2
            else:
                p2_soft[hair_clean & (~eye_seam) & (~gloves_raw)] = 255
            p2_soft[eye_box_protect | thigh_protect | gloves_raw | (body_inpaint & (~hair_clean))] = 0
            p2_hair_patch = np.zeros_like(hair_only)
            p2_hair_patch[hair_tint & p2_inpaint] = True
            if np.any(forehead_bang_unlock):
                fh_p2 = forehead_bang_unlock & (~eye_box_protect) & (~eye_seam) & (~gloves_raw)
                p2_inpaint = p2_inpaint | fh_p2
                ctx["inpaint_mask_768"] = ctx.get("inpaint_mask_768", inpaint_mask) | fh_p2
                p2_soft[fh_p2] = 255
                p2_hair_patch |= fh_p2
            if np.any(twin_tuft_mask):
                p2_hair_patch |= (twin_tuft_mask & p2_inpaint)
            if np.any(twin_tie_mask):
                p2_hair_patch |= (twin_tie_mask & p2_inpaint)
            p2_seed_rgb = base_for_inpaint
            p2_canny_src = canny_edges
            p2_hair_zone_out = hair_inpaint_only
            seed_tie_m = match_colors(mat_work, [HAIR_TIE_RGB])
            seed_hair_m = match_colors(mat_work, [HAIR_RGB]) & (~seed_tie_m)
            p2_chroma_mask, p2_chroma_seed, p2_tie_chroma_mask, p2_tie_chroma_seed = _chroma_masks(seed_hair_m, seed_tie_m, p2_inpaint)
            if any(k in hp_low for k in MULTI_HAIR_KEYS):
                p2_chroma_mask = np.zeros_like(p2_chroma_mask)
        ctx["split"] = {
            "p1_has_work": bool(np.any(p1_soft > 10)),
            "p1_base": p1_base,
            "p1_soft": p1_soft,
            "p1_canny": np.stack([p1_canny] * 3, axis=-1),
            "p2_soft": p2_soft,
            "p2_hair_seed_rgb": p2_seed_rgb,
            "p2_hair_patch": p2_hair_patch,
            "p2_canny_hair": p2_canny_src,
            "p2_hair_zone": p2_hair_zone_out,
            "p2_chroma_mask": p2_chroma_mask,
            "p2_chroma_seed": p2_chroma_seed,
            "p2_tie_chroma_mask": p2_tie_chroma_mask,
            "p2_tie_chroma_seed": p2_tie_chroma_seed,
        }
    return base_fn, mask_fn, canny_fn, ctx


def _color_label(val: str) -> str:
    """Resolve a color name or #RRGGBB hex to its closest palette color name for SDXL prompts."""
    cname = first_color_name(val, CLOTH_COLOR_ALIASES)
    if cname:
        return cname
    rgb = parse_color(val)
    if not rgb:
        return ""
    return min(
        SKIRT_COLORS.items(),
        key=lambda kv: sum((a - b) ** 2 for a, b in zip(rgb, kv[1])),
    )[0]


def _rgb_to_label(rgb: tuple[int, int, int] | None) -> str:
    if rgb is None:
        return ""
    return min(SKIRT_COLORS.items(), key=lambda kv: sum((a - b) ** 2 for a, b in zip(rgb, kv[1])))[0]


def stage_ip_ref_square(src_path: str, dst_fn: str, size: int = 1024) -> str:
    """Letterbox reference PNG onto a white square so CLIP-ViT-H never crops ribbons or boots."""
    with Image.open(src_path) as im:
        rgba = im.convert("RGBA")
        scale = min(size / rgba.width, size / rgba.height)
        nw, nh = max(1, int(round(rgba.width * scale))), max(1, int(round(rgba.height * scale)))
        resized = rgba.resize((nw, nh), Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", (size, size), (255, 255, 255, 255))
        canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2), resized)
        canvas.convert("RGB").save(os.path.join(COMFY_INPUT, dst_fn))
    return dst_fn


def stage_head_crop_ref(src_path: str, dst_fn: str, size: int = 1024, crop_frac: float = 0.35) -> str:
    """Crop upper head/hair region of a standing ref onto a white square so hair-pass IP ignores skirts/boots."""
    with Image.open(src_path) as im:
        rgba = im.convert("RGBA")
        arr = np.asarray(rgba)
        ys, xs = np.where(arr[:, :, 3] > 20)
        if len(ys):
            y0 = max(0, int(ys.min()) - 12)
            y1 = min(arr.shape[0], y0 + max(120, int((int(ys.max()) - int(ys.min())) * crop_frac)))
            cx = int(xs.mean())
            half = max((y1 - y0) // 2 + 36, 175)
            x0, x1 = max(0, cx - half), min(arr.shape[1], cx + half)
            rgba = rgba.crop((x0, y0, x1, y1))
        scale = min(size / rgba.width, size / rgba.height)
        nw, nh = max(1, int(round(rgba.width * scale))), max(1, int(round(rgba.height * scale)))
        resized = rgba.resize((nw, nh), Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", (size, size), (255, 255, 255, 255))
        canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2), resized)
        canvas.convert("RGB").save(os.path.join(COMFY_INPUT, dst_fn))
    return dst_fn


def _crop_box_64(mask: np.ndarray, pad: int = 96, min_sz: int = 512, img_sz: int = 1024) -> tuple[int, int, int, int]:
    """Return a [0..img_sz] crop box around mask pixels whose width/height are multiples of 64."""
    ys, xs = np.where(mask)
    if not len(ys):
        return 0, 0, min_sz, min_sz
    x0, x1 = max(0, int(xs.min()) - pad), min(img_sz, int(xs.max()) + 1 + pad)
    y0, y1 = max(0, int(ys.min()) - pad), min(img_sz, int(ys.max()) + 1 + pad)
    bw = min(img_sz, max(min_sz, ((x1 - x0 + 63) // 64) * 64))
    bh = min(img_sz, max(min_sz, ((y1 - y0 + 63) // 64) * 64))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    nx0 = max(0, min(img_sz - bw, cx - bw // 2))
    ny0 = max(0, min(img_sz - bh, cy - bh // 2))
    return nx0, ny0, nx0 + bw, ny0 + bh


def order_frames_anchor_first(frames: list[str]) -> list[str]:
    """Ensure 'idle-1' runs first when present so it can anchor subsequent frames."""
    return ["idle-1", *[f for f in frames if f != "idle-1"]] if "idle-1" in frames else list(frames)


def run_comfy(
    base_fn: str,
    mask_fn: str,
    canny_fn: str,
    ref_fn: str,
    frame: str,
    args,
    has_eyes: bool = True,
    anchor_fn: str = "",
    pass_mode: str = "",
    seed_hair_match: bool = False,
) -> str:
    motion_name, order_str = frame.rsplit("-", 1)
    motion_tag = f"motion_{motion_name}, frame_{int(order_str):02d}"
    accent_col = _color_label(getattr(args, "accent_color", "")) or (first_color_name(getattr(args, "skirt_prompt", "")) if args.skirt else "")
    bra_col = accent_col or "teal"
    shorts_col = _color_label(getattr(args, "shorts_color", "")) or bra_col
    glove_col = _color_label(getattr(args, "glove_color", ""))
    cuff_col = _color_label(getattr(args, "cuff_color", ""))
    boot_col = _color_label(getattr(args, "boot_color", ""))
    glove_txt = f"{glove_col or 'red'} boxing gloves" + (f" with {cuff_col} cuffs" if cuff_col else "")
    boot_txt = f"{boot_col} boxing boots" if boot_col else ("white boxing boots" if args.match_outfit else "blue boots")
    topless = bool(getattr(args, "topless", False))
    top_txt = "topless, bare chest, breasts, nipples, nsfw" if topless else f"{bra_col} sports bra"
    trim_col = _rgb_to_label(_infer_secondary_color(getattr(args, "skirt_prompt", ""), parse_color(shorts_col or bra_col)))
    sp_txt = (getattr(args, "skirt_prompt", "") or "").strip()
    sp_main_col = first_color_name(re.split(r"\bwith\b", sp_txt.lower(), maxsplit=1)[0], CLOTH_COLOR_ALIASES) or shorts_col
    if args.skirt:
        wb_txt = f", ribbed {trim_col} waistband, {trim_col} trim" if (trim_col and "waistband" not in sp_txt.lower()) else ", ribbed waistband"
        navy_hint = "dark blue, " if sp_main_col == "navy" else ""
        sk_emph = f"({navy_hint}{sp_main_col} pleated skirt, {sp_txt}:1.30)" if sp_main_col else f"{sp_txt}, pleated skirt"
        bot_txt = f"{sk_emph}, skirt hem{wb_txt}"
    elif args.match_outfit:
        bot_txt = f"({shorts_col} boxing shorts:1.25) with {trim_col or 'white'} trim, ribbed waistband"
    else:
        bot_txt = "cyan shorts"
    outfit_txt = f"{top_txt}, {bot_txt}, {boot_txt}, {glove_txt}"
    hp_low = args.hair_prompt.lower()
    hair_pos = args.hair_prompt
    neg = (
        "lowres, bad anatomy, extra arms, extra hands, blurry, watermark, text, photorealistic, 3d, "
        "chromatic aberration, color fringing, white outline, blue outline, sticker, washed out, pale colors, desaturated"
    )
    if topless:
        neg += ", (sports bra, bra, chest strap:1.25), bandeau, sarashi, chest wrap, bandages, bikini top, tank top, nippleless, censored, barbie doll anatomy"
    hp_hair_only = re.sub(r"\b\w+\s+(?:hair\s+)?(?:ribbons?|bows?|hairbands?|headbands?|circlets?|tiaras?|hair\s+ties?)\b", "", hp_low)
    is_multi_h = any(k in hp_low for k in MULTI_HAIR_KEYS)
    if not any(k in hp_hair_only for k in ("blue", "cyan", "teal", "aqua", "navy", "azure", "indigo")):
        neg += ", blue hair"
    if not is_multi_h and any(k in hp_hair_only for k in ("black", "dark", "brunette")) and not any(k in hp_hair_only for k in ("silver", "grey", "gray", "white", "ash")):
        neg += ", silver hair, grey hair, gray hair, white hair"
    if not is_multi_h and any(k in hp_hair_only for k in ("silver", "grey", "gray", "white")) and not any(k in hp_hair_only for k in ("black", "dark")):
        neg += ", black hair, dark hair, brown hair"
    if not is_multi_h and not any(k in hp_hair_only for k in ("blonde", "blond", "yellow", "gold", "amber", "orange", "brown", "brunette", "auburn", "chestnut")):
        neg += ", blonde hair, yellow hair"
    if not is_multi_h and not any(k in hp_hair_only for k in ("green", "emerald", "mint", "lime", "olive", "turquoise", "aqua", "teal")):
        neg += ", green hair"
    if not is_multi_h and any(k in hp_hair_only for k in ("black",)) and not any(k in hp_hair_only for k in ("brown", "brunette", "auburn", "chestnut", "blonde", "blond")):
        neg += ", brown hair"
    # Replace non-Danbooru 'silver ash' modifier with standard silver/grey tag across illust and motion
    hair_pos = normalize_hair_prompt(hair_pos)
    if getattr(args, "style", "") == "half_up" and "braid" not in hp_low:
        hair_pos += ", (french braid:1.15)"
    if _has_textured_hair_prompt(hp_low):
        hair_pos = re.sub(
            r"\b(?:wavy|curly|fluffy|messy)\s+hair\b|\bringlets\b",
            lambda m: m.group(0) if ":" in m.group(0) else f"({m.group(0)}:1.30)",
            hair_pos,
            flags=re.IGNORECASE,
        )
        if "straight" not in hp_low:
            neg += ", straight hair, flat hair"
    hs = getattr(args, "hair_sub", "") or ""
    if "twin_bun" in hs:
        hair_pos += ", (double bun, twin hair buns, odango:1.30)"
    if "top_bun" in hs:
        hair_pos += ", (single hair bun, topknot, half up:1.25)"
    if "hime_locks" in hs:
        hair_pos += ", (hime cut, blunt sidelocks:1.25)"
    if "one_eye_bangs" in hs or "bangs_one_eye" in hs:
        hair_pos += ", (hair over one eye, asymmetrical bangs, opaque thick bangs hiding eye:1.30)"
        neg += ", both eyes visible, eye visible through hair, visible eyeball, translucent hair"
    explicit_back = getattr(args, "hair_back", "") or getattr(args, "hair_part", "") or ""
    explicit_bangs = getattr(args, "hair_bangs", "") or next((s.strip() for s in hs.split(",") if s.strip().startswith("bangs_")), "")
    if explicit_back:
        hair_pos = compose_modular_hair_prompt(hair_pos, explicit_back, explicit_bangs, hs)
        raw_hp = args.hair_prompt or ""
        hp_low = raw_hp.lower() if not explicit_bangs else f"{raw_hp} {MODULAR_BANGS_TAGS.get(explicit_bangs, '')}".lower()
    if "animal" not in hp_low and "cat ear" not in hp_low and "fox ear" not in hp_low and "wolf ear" not in hp_low and "horn" not in hp_low:
        neg += ", animal ears, wolf ears, fox ears, cat ears, tail"
    if getattr(args, "style", "") == "_bald_base" and explicit_back and not explicit_bangs:
        no_bangs_req = True
        forehead_open = True
    else:
        forehead_open = any(k in hp_low for k in FOREHEAD_OPEN_KEYS) and not (explicit_bangs in ("bangs_blunt", "bangs_sideswept", "bangs_messy", "bangs_hime"))
        no_bangs_req = any(k in hp_low for k in ("no bangs", "swept back", "pulled back", "all back", "slicked back")) and not explicit_bangs
    if explicit_bangs in ("bangs_center", "bangs_parted", "bangs_sidelocks"):
        b_tag = MODULAR_BANGS_TAGS.get(explicit_bangs, "parted bangs")
        hair_pos += f", ({b_tag}:1.25)"
        neg += ", blunt bangs, thick bangs, hair over eyes"
    elif explicit_bangs:
        b_tag = MODULAR_BANGS_TAGS.get(explicit_bangs, "")
        if b_tag:
            hair_pos += f", ({b_tag}:1.25)"
    elif forehead_open:
        if no_bangs_req:
            hair_pos = re.sub(r"\bparted\s+bangs\b,?\s*", "", hair_pos, flags=re.IGNORECASE).strip(" ,")
            hair_pos += ", (bare forehead, forehead, hair pulled back, clean hairline:1.30)"
            neg += ", bangs, parted bangs, blunt bangs, thick bangs, swept bangs, hair over eyes, hair between eyes, fringe"
        else:
            hair_pos += ", (forehead, parted bangs:1.25)"
            neg += ", blunt bangs, thick bangs, hair over eyes"
    if "bun" in hp_low or "chignon" in hp_low or "top_bun" in hs or "twin_bun" in hs:
        neg += ", cinnamon roll, spiral bun, concentric circles, mickey mouse ears, bear ears"
    tied_keys = ("ponytail", "pony", "twin", "tied", "bun", "chignon", "braid", "cornrow", "intake", "side up", "side-up", "half up", "half-up", "pigtail", "updo", "drill")
    extra_low = (getattr(args, "extra", "") or "").lower()
    has_band = ("headband" in hs) or any(k in (hp_low + " " + extra_low) for k in ("hairband", "headband", "circlet", "tiara"))
    tie_col = _extract_tie_color(hair_pos)
    if has_band:
        # Danbooru/Animagine maps "headband" to a forehead sweatband; use "hairband" for a crown alice band
        hair_pos = re.sub(r"\bheadbands?\b", "hairband", hair_pos, flags=re.IGNORECASE)
        neg += ", sweatband, hachimaki, bandana"
    if "headband" in hs:
        hair_pos += f", ({tie_col} hairband:1.30)" if tie_col else ", (hairband:1.30)"
    tie_neg = ""
    if not any(k in hp_low for k in tied_keys):
        hair_pos += ", hair down, loose hair"
        tie_neg = ", ponytail, high ponytail, side ponytail, twin tails, tied hair, hair tie, hair ribbon, red ribbon"
    else:
        has_rib = any(k in hp_low for k in ("ribbon", "bow", "hairband", "headband", "hair tie"))
        if not has_rib:
            tie_neg = ", hair ribbon, hair bow, ribbon, bow"
        else:
            if tie_col:
                hair_pos = re.sub(
                    rf"\b({re.escape(tie_col)})\s+(?:hair\s+)?((?:ribbon|bow)s?|hairbands?|headbands?|circlets?|tiaras?|hair\s+ties?)\b",
                    r"(\1 \2:1.25)",
                    hair_pos,
                    flags=re.IGNORECASE,
                )
                white_fam = {"white", "silver", "grey", "gray"}
                skip_rib = white_fam if tie_col in white_fam else {tie_col}
                for stray in ("red", "white", "black", "pink", "blue", "yellow", "green", "purple"):
                    if stray not in skip_rib:
                        tie_neg += f", {stray} ribbon"
            elif not any(k in hp_low for k in ("white", "silver", "white tie", "white ribbon", "hairband", "headband")):
                tie_neg = ", white hairband, white hair tie, white ribbon"
    if not has_band:
        tie_neg += ", hairband, headband"
    if _is_one_side_up_prompt(hp_low):
        if re.search(r"\bone[- ]side up\b", hair_pos, flags=re.IGNORECASE):
            hair_pos = re.sub(r"\bone[- ]side up\b", lambda m: m.group(0) if ":" in m.group(0) else f"({m.group(0)}:1.25)", hair_pos, flags=re.IGNORECASE)
        else:
            hair_pos += ", (one side up:1.25)"
        tie_neg += ", symmetrical hair, two-side up, twin tails, twintails, pigtails, double bun"
    neg += tie_neg
    if not has_eyes:
        if any(k in hp_low for k in ("over eyes", "covering eyes", "hidden eyes", "shaded eyes")):
            hair_pos += ", hair over eyes, bangs covering eyes"
        else:
            hair_pos += ", closed eyes"
        neg += ", eyes, open eyes, wide-eyed, red eyes, pupils"
    ref_is_topless = False
    ref_path = getattr(args, "ref_image", "") or ""
    if ref_path and os.path.isfile(ref_path + ".json"):
        try:
            with open(ref_path + ".json", encoding="utf-8") as rjf:
                rj = json.load(rjf)
                rcp = rj.get("custom_parts") or {}
                ref_is_topless = bool(rcp.get("topless")) or detect_topless(rj.get("custom_prompt", ""))
        except Exception:
            ref_is_topless = False

    free_hair = (forehead_open or "twintail" in hp_low or "twin tail" in hp_low or any(k in hp_low for k in ("drill", "blunt", "hime", "side up", "side-up", "half up", "half-up", "pigtail")))
    base_d = 1.0 if topless else (0.92 if free_hair else (0.90 if args.skirt else 0.80))
    denoise_val = min(args.denoise, base_d) if has_eyes else min(args.denoise, 0.96 if topless else (0.85 if (free_hair or args.skirt) else 0.75))
    lora_str = min(args.lora_strength, 0.72 if ref_is_topless else 0.48) if topless else args.lora_strength
    eye_col = _color_label(getattr(args, "eye_color", ""))
    eye_txt = f", {eye_col} eyes" if (has_eyes and eye_col) else ""
    # Only keep head/hair accessories from extra in motion frames; suppress skin/neck props that flicker behind gloves/chin
    _hair_extra_keys = ("hairband", "headband", "hairpin", "hairclip", "hair clip", "hair ornament", "ribbon", "bow", "beret")
    extra_raw = (getattr(args, "extra", "") or "").strip()
    hair_extras = [p.strip() for p in extra_raw.split(",") if p.strip() and any(k in p.lower() for k in _hair_extra_keys)]
    extra_txt = ", ".join(f"({p}:1.20)" if ":" not in p else p for p in hair_extras)
    if any(k in extra_raw.lower() for k in ("choker", "collar", "necklace", "bandage", "scar")):
        neg += ", choker, necklace, bandage, face bandage"
    pos_extras = f", {extra_txt}" if extra_txt else ""
    pos = (
        f"bloomblow_motion, 1girl, female boxer, boxing gloves, facing right, side view, {motion_tag}, "
        f"{hair_pos}{eye_txt}{pos_extras}, {outfit_txt}, vibrant colors, crisp dark outline, simple background, white background"
    )
    if args.skirt:
        neg += ", boxing shorts, dolphin shorts, split hem, belt buckle, waistband emblem, logo"
        sp_low = sp_txt.lower()
        if not any(k in sp_low for k in ("drawstring", "waist tie", "front bow")):
            neg += ", drawstring, waist tie, front bow"
        if not any(k in sp_low for k in ("stripe", "plaid", "check")):
            neg += ", striped skirt, plaid skirt, checkered"
        blue_fam = {"blue", "cyan", "teal", "aqua"}
        skip_sk = {"navy"} if sp_main_col == "navy" else (blue_fam if sp_main_col in blue_fam else ({sp_main_col} if sp_main_col else set()))
        for stray in ("red", "white", "black", "light blue", "pink", "gray", "blue", "navy", "green", "yellow", "teal", "purple"):
            if stray not in skip_sk:
                neg += f", {stray} skirt"
        if "red" not in sp_txt.lower() and sp_main_col != "red" and trim_col != "red":
            neg += ", red waistband"
    if pass_mode == "body":
        pos = (
            f"bloomblow_motion, 1girl, female boxer, (bald head, shaved head:1.15), boxing gloves, facing right, side view, "
            f"{motion_tag}{eye_txt}, {outfit_txt}, vibrant colors, crisp dark outline, simple background, white background"
        )
        neg = "hair, long hair, short hair, bangs, ponytail, twin tails, twin braids, ribbon, hair ribbon, hairbow, hairband, " + neg
        denoise_val = min(args.denoise, 1.0 if topless else 0.90)
    elif pass_mode == "hair":
        eff_eye_txt = "" if ("one_eye_bangs" in hs or "bangs_one_eye" in hs or getattr(args, "hair_bangs", "") == "bangs_one_eye") else eye_txt
        pos = (
            f"bloomblow_motion, 1girl, female boxer, facing right, side view, {motion_tag}, "
            f"{hair_pos}{eff_eye_txt}{pos_extras}, vibrant colors, crisp dark outline, simple background, white background"
        )
        neg = (
            "lowres, bad anatomy, extra arms, blurry, watermark, text, photorealistic, 3d, "
            "chromatic aberration, color fringing, white outline, blue outline, sticker, "
            "(boxing shorts, pleated skirt, sports bra, boxing gloves, boots:1.15)"
        ) + tie_neg
        hp_hair_only_2 = re.sub(r"\b\w+\s+(?:hair\s+)?(?:ribbon|bow|hairband|hair\s+tie)s?\b", "", hp_low)
        if not any(k in hp_hair_only_2 for k in ("blue", "cyan", "teal", "aqua", "navy", "azure", "indigo")):
            neg += ", blue hair"
        if any(k in hp_low for k in ("black", "dark", "brunette")) and not any(k in hp_low for k in ("silver", "grey", "gray", "white", "ash")):
            neg += ", silver hair, grey hair, white hair"
        if any(k in hp_low for k in ("silver", "grey", "gray", "white")) and not any(k in hp_low for k in ("black", "dark", "two-tone", "multicolored", "streaked")):
            neg += ", black hair, dark hair, brown hair"
        if not has_eyes:
            neg += ", eyes, open eyes, wide-eyed, red eyes, pupils"
        if "bun" in hp_low:
            neg += ", cinnamon roll, spiral bun, concentric circles, mickey mouse ears, bear ears, pasted button"
        lora_str = args.lora_strength
        has_part = bool(getattr(args, "hair_part", "") or getattr(args, "hair_sub", ""))
        has_bun_sub = "twin_bun" in (getattr(args, "hair_sub", "") or "")
        p_den = 0.82
        denoise_val = min(args.denoise, (p_den if has_part else (0.85 if seed_hair_match else 1.0)) if has_eyes else (0.85 if has_part else 0.92))

    prefix = f"BloomBlowAutoTmp/{frame}"
    ckpt_name = getattr(args, "ckpt_name", "") or "animagine-xl-3.1.safetensors"
    is_wai = "wai" in ckpt_name.lower() or "illustrious" in ckpt_name.lower()
    if is_wai and "halo" not in neg.lower():
        neg = neg + ", glow, aura, halo"
    cfg_val = float(getattr(args, "cfg", 0.0) or (5.5 if is_wai else 6.5))
    ip_file = getattr(args, "ip_file", "") or ("ip_adapter_Noobtest_800000.bin" if is_wai else "ip-adapter-plus_sdxl_vit-h.safetensors")
    wf = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt_name}},
        "2": {"class_type": "LoraLoader", "inputs": {"model": ["1", 0], "clip": ["1", 1], "lora_name": args.lora, "strength_model": lora_str, "strength_clip": lora_str}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 1], "text": pos}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 1], "text": neg}},
        "5": {"class_type": "LoadImage", "inputs": {"image": base_fn}},
        "6": {"class_type": "LoadImage", "inputs": {"image": mask_fn}},
        "7": {"class_type": "LoadImage", "inputs": {"image": canny_fn}},
        "8": {"class_type": "ImageToMask", "inputs": {"image": ["6", 0], "channel": "red"}},
        "9": {"class_type": "VAEEncode", "inputs": {"pixels": ["5", 0], "vae": ["1", 2]}},
        "10": {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["9", 0], "mask": ["8", 0]}},
        "12": {"class_type": "ControlNetLoader", "inputs": {"control_net_name": "controlnet-canny-sdxl-1.0.safetensors"}},
        "13": {"class_type": "ControlNetApplyAdvanced", "inputs": {"positive": ["3", 0], "negative": ["4", 0], "control_net": ["12", 0], "image": ["7", 0], "strength": args.canny_strength, "start_percent": 0.0, "end_percent": 0.85}},
        "14": {"class_type": "KSampler", "inputs": {
            "model": ["2", 0], "seed": args.seed, "steps": 28, "cfg": cfg_val,
            "sampler_name": getattr(args, "sampler", "euler"),
            "scheduler": getattr(args, "scheduler", "normal"),
            "positive": ["13", 0], "negative": ["13", 1],
            "latent_image": ["10", 0], "denoise": denoise_val
        }},
        "15": {"class_type": "VAEDecode", "inputs": {"samples": ["14", 0], "vae": ["1", 2]}},
        "16": {"class_type": "SaveImage", "inputs": {"images": ["15", 0], "filename_prefix": prefix}}
    }
    primary_ip = ref_fn or anchor_fn
    secondary_ip = anchor_fn if (ref_fn and anchor_fn and anchor_fn != ref_fn) else ""
    if primary_ip and float(args.ip_weight) > 0:
        if is_wai:
            ip_wt_type, ip_w, ip_end_at = "style transfer", min(args.ip_weight, 0.42), 0.68
        elif pass_mode == "hair":
            ip_wt_type, ip_w, ip_end_at = "linear", min(args.ip_weight, 0.42), 0.78
        elif topless and (not ref_is_topless):
            # Use style transfer only when ref wears a bra/top so raised arms never project a bra band across chest
            ip_wt_type, ip_w, ip_end_at = "style transfer", min(args.ip_weight, 0.35), 0.62
        elif topless:
            ip_wt_type, ip_w, ip_end_at = "linear", min(args.ip_weight, 0.36), 0.80
        else:
            ip_wt_type, ip_w, ip_end_at = "linear", args.ip_weight, 0.85
        ip_combine = getattr(args, "ip_combine", "concat")
        wf["20"] = {"class_type": "IPAdapterModelLoader", "inputs": {"ipadapter_file": ip_file}}
        wf["21"] = {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"}}
        wf["22"] = {"class_type": "LoadImage", "inputs": {"image": primary_ip}}
        ip_img_ref = ["22", 0]
        if secondary_ip:
            wf["24"] = {"class_type": "LoadImage", "inputs": {"image": secondary_ip}}
            wf["25"] = {"class_type": "ImageBatch", "inputs": {"image1": ["22", 0], "image2": ["24", 0]}}
            ip_img_ref = ["25", 0]
        wf["23"] = {"class_type": "IPAdapterAdvanced", "inputs": {
            "model": ["2", 0], "ipadapter": ["20", 0], "image": ip_img_ref, "clip_vision": ["21", 0],
            "weight": ip_w, "weight_type": ip_wt_type, "combine_embeds": ip_combine if secondary_ip else "concat",
            "start_at": 0.0, "end_at": ip_end_at, "embeds_scaling": "V only"
        }}
        wf["14"]["inputs"]["model"] = ["23", 0]
    payload = json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode("utf-8")
    pid = json.loads(
        urllib.request.urlopen(
            urllib.request.Request(f"{COMFY_URL}/prompt", data=payload, headers={"Content-Type": "application/json"}),
            timeout=30,
        ).read()
    )["prompt_id"]
    for _ in range(180):
        time.sleep(2)
        h = comfy_history(pid)
        if pid in h:
            item = h[pid]
            if item["status"]["status_str"] != "success":
                raise RuntimeError(f"ComfyUI failed: {item['status']}")
            img = item["outputs"]["16"]["images"][0]
            return os.path.join(COMFY_OUTPUT, img.get("subfolder", ""), img["filename"])
    raise TimeoutError(f"Timed out generating {frame}")


def comfy_history(pid: str, retries: int = 5) -> dict:
    """Fetch ComfyUI /history/{pid} with tolerance for transient local socket hiccups."""
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(f"{COMFY_URL}/history/{pid}", timeout=15) as resp:
                return json.loads(resp.read())
        except (urllib.error.URLError, ConnectionResetError, ConnectionAbortedError, TimeoutError, http.client.HTTPException) as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(1.5)
    raise RuntimeError(f"ComfyUI 연결 끊김 (/history/{pid}): {last_exc}") from last_exc


def remove_white_bg_flood(
    rgb: np.ndarray,
    outside_seeds: np.ndarray,
    hair_air: np.ndarray | None = None,
    hair_protect: np.ndarray | None = None,
    skirt_shield: np.ndarray | None = None,
    isnet_prob: np.ndarray | None = None,
    inpaint_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Flood-fill studio white background and decontaminate anti-aliased fringe pixels against #FFFFFF."""
    max_c = rgb.max(axis=-1).astype(np.int16)
    min_c = rgb.min(axis=-1).astype(np.int16)
    warm_diff = rgb[:, :, 0].astype(np.int16) - rgb[:, :, 2].astype(np.int16)
    shield = skirt_shield if skirt_shield is not None else np.zeros(rgb.shape[:2], dtype=bool)
    min_bg = 226 if isnet_prob is not None else 234
    is_near_white = (min_c >= min_bg) & ((max_c - min_c) <= 18) & (warm_diff <= 12) & (~shield)
    if hair_protect is not None:
        # Never let exterior white flood-fill swallow silver/white hair interior unless it is pure studio white (>= 253)
        is_near_white &= (~hair_protect) | ((min_c >= 253) & ((max_c - min_c) <= 3))
    is_near_white = is_near_white.astype(np.uint8)

    # Flood-fill from borders + all transparent non-mask pixels in one pass
    _, comp_bg = cv2.connectedComponents(is_near_white, connectivity=4)
    seed_ids = (
        set(np.unique(comp_bg[0, :]))
        | set(np.unique(comp_bg[-1, :]))
        | set(np.unique(comp_bg[:, 0]))
        | set(np.unique(comp_bg[:, -1]))
    )
    if np.any(outside_seeds):
        seed_ids |= set(np.unique(comp_bg[outside_seeds]))
    seed_ids.discard(0)
    ext_bg = np.isin(comp_bg, list(seed_ids))
    if isnet_prob is not None and inpaint_mask is not None:
        ext_bg |= outside_seeds & False  # no-op guard for mask clarity
        orig_air_in = (~outside_seeds) & inpaint_mask & (hair_air if hair_air is not None else True)
        ext_bg |= orig_air_in & (~shield) & (min_c >= 232) & ((max_c - min_c) <= 14) & (isnet_prob < 0.25)

    lum = rgb.astype(np.float32).mean(axis=-1)
    alpha = np.where(ext_bg, 0.0, 1.0).astype(np.float32)
    out_rgb = rgb.astype(np.float32)

    fringe_k = (7, 7) if isnet_prob is not None else (5, 5)
    fringe = (cv2.dilate(ext_bg.astype(np.uint8), np.ones(fringe_k, np.uint8), iterations=1) > 0) & (~ext_bg) & (~shield)
    decontam = fringe & (lum > 105.0) & ((max_c - min_c) <= 28) & (warm_diff <= 14)
    if np.any(decontam):
        a = np.clip((255.0 - lum[decontam]) / 180.0, 0.0, 1.0)
        if isnet_prob is not None:
            a = np.where(isnet_prob[decontam] < 0.15, a * 0.5, a)
        keep = a >= 0.08
        rgb_d = out_rgb[decontam].copy()
        a_k = np.maximum(a[keep, None], 0.08)
        rgb_d[keep] = np.clip((rgb_d[keep] - (1.0 - a_k) * 255.0) / a_k, 0.0, 255.0)
        rgb_d[~keep] = 0.0
        out_rgb[decontam] = rgb_d
        alpha[decontam] = np.where(keep, a, 0.0)

    rgba = np.dstack([out_rgb, np.clip(alpha * 255.0, 0.0, 255.0)])
    return np.clip(rgba, 0, 255).astype(np.uint8)


def clean_trapped_hair_white(
    rgba: np.ndarray,
    orig_rgba: np.ndarray,
    mat: np.ndarray,
    erase_mask: np.ndarray | None = None,
    inpaint_mask: np.ndarray | None = None,
    topless: bool = False,
    skull_zone: np.ndarray | None = None,
    protect_white_hair: bool = False,
) -> np.ndarray:
    """Post-process removal of white background pockets trapped between hair curls, outlines, and body/arms."""
    hair = match_colors(mat, [HAIR_RGB, HAIR_TIE_RGB])
    prot_list = [SHORTS_MAIN_RGB, SHORTS_TRIM_RGB, GLOVE_MAIN_RGB, GLOVE_CUFF_RGB, BOOT_MAIN_RGB, BOOT_SOLE_RGB, SKIN_RGB, EYE_RGB]
    if not topless:
        prot_list += [BRA_MAIN_RGB, BRA_TRIM_RGB]
    protected = match_colors(mat, prot_list)
    hair_reach = cv2.dilate(hair.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (141, 141))) > 0
    shorts_m = match_colors(mat, [SHORTS_MAIN_RGB, SHORTS_TRIM_RGB])
    shorts_zone = cv2.dilate(shorts_m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (85, 85))) > 0
    if np.any(shorts_m):
        shorts_zone[: int(np.where(shorts_m)[0].min()) + 8, :] = False
    if inpaint_mask is not None:
        hair_reach |= inpaint_mask
    air_or_erased = orig_rgba[:, :, 3] == 0
    if erase_mask is not None:
        air_or_erased |= erase_mask
    hair_cand = air_or_erased & (rgba[:, :, 3] > 40) & hair_reach & (~protected)

    rgb = rgba[:, :, :3]
    mn = rgb.min(axis=-1).astype(np.int16)
    mx = rgb.max(axis=-1).astype(np.int16)
    lum = rgb.mean(axis=-1)
    pw = hair_cand & (mn >= 238) & ((mx - mn) <= 16)
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(pw.astype(np.uint8))
    remove = np.zeros(rgba.shape[:2], dtype=bool)
    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 4:
            continue
        comp = (lbl == i)
        in_shorts_z = bool(np.any(shorts_zone & comp))
        med_mn = int(np.median(mn[comp]))
        med_chr = int(np.median(mx[comp] - mn[comp]))
        ring = (cv2.dilate(comp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (~comp)
        if not np.any(ring):
            continue
        col_hair = float(((lum[ring] >= 165) & ((mx[ring] - mn[ring]) >= 18) & (~protected[ring])).mean())
        outline_or_air = float(((lum[ring] < 165) | (rgba[ring, 3] < 80) | protected[ring]).mean())
        if med_mn >= (253 if in_shorts_z else 250) and med_chr <= (1 if in_shorts_z else 3):
            if col_hair < 0.35 and outline_or_air >= (0.45 if in_shorts_z else 0.25):
                remove |= comp
                continue
        # Outside upper-crown/tie zone & shorts, catch AA-fringed trapped white air pockets inside back/tail hair waves
        if (not protect_white_hair) and (not in_shorts_z) and skull_zone is not None and (not np.any(skull_zone & comp)):
            orig_air = float((orig_rgba[comp, 3] == 0).mean())
            if orig_air >= 0.85 and med_mn >= 238 and med_chr <= 4:
                ring11 = (cv2.dilate(comp.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & (~comp) & (~pw)
                oa_wide = float(((lum[ring11] < 170) | (rgba[ring11, 3] < 80) | protected[ring11]).mean()) if np.any(ring11) else 0.0
                if (col_hair < 0.25 and oa_wide >= 0.35) or (med_mn >= 248 and oa_wide >= 0.22):
                    remove |= comp

    out = rgba.copy().astype(np.float32)
    if np.any(remove):
        out[remove] = 0
        fringe = (
            (cv2.dilate(remove.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
            & (~remove)
            & (out[:, :, 3] > 0)
            & (lum > 185)
            & ((mx - mn) <= 32)
        )
        if np.any(fringe):
            a = np.clip((255.0 - lum[fringe]) / 90.0, 0.0, 1.0)
            keep = a >= 0.12
            rgb_f = out[fringe, :3].copy()
            rgb_f[~keep] = 0.0
            a_k = a[keep, None]
            rgb_f[keep] = np.clip((rgb_f[keep] - (1.0 - a_k) * 255.0) / a_k, 0.0, 255.0)
            out[fringe, :3] = rgb_f
            out[fringe, 3] = np.where(keep, np.clip(out[fringe, 3] * a, 0.0, 255.0), 0.0)

    # Remove tiny isolated white background dust specks outside the main silhouette
    n_fg, fg_lbl, fg_stats, _ = cv2.connectedComponentsWithStats((out[:, :, 3] > 20).astype(np.uint8))
    for i in range(1, n_fg):
        if int(fg_stats[i, cv2.CC_STAT_AREA]) <= 15:
            comp = (fg_lbl == i)
            if int(np.median(mn[comp])) >= 220 and int(np.median(mx[comp] - mn[comp])) <= 20:
                out[comp] = 0

    return np.clip(out, 0, 255).astype(np.uint8)


def composite_output(
    ctx: dict,
    gen_path: str,
    skirt: bool,
    out_path: str,
    preview_path: str | None = None,
    topless: bool = False,
):
    orig_rgba = ctx["orig_1254"]
    mat = ctx["mat_1254"]
    h, w = orig_rgba.shape[:2]

    inpaint_1254 = np.asarray(
        Image.fromarray(np.where(ctx["inpaint_mask_768"], 255, 0).astype(np.uint8), mode="L").resize((w, h), Image.Resampling.NEAREST)
    ) > 127
    sz_768 = ctx.get("skull_zone_768")
    skull_1254 = (
        np.asarray(Image.fromarray(np.where(sz_768, 255, 0).astype(np.uint8), mode="L").resize((w, h), Image.Resampling.NEAREST)) > 127
        if sz_768 is not None
        else None
    )

    with Image.open(gen_path) as im_g:
        gen_rgb = np.asarray(im_g.convert("RGB").resize((w, h), Image.Resampling.LANCZOS))

    hair_raw, erase_mask, eye_protect, _ = build_face_hair_masks(mat)
    eye_protect = eye_protect & (~hair_raw)
    # Also strip residual blue-tinted seed hair anti-aliasing on mat==(0,0,0) next to bangs/ears so old blue fringes never leak onto recolored hair
    seed_rim_blue = (
        (cv2.dilate(hair_raw.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
        & (mat.sum(axis=-1) == 0)
        & (orig_rgba[:, :, 3] > 20)
        & ((orig_rgba[:, :, 2].astype(np.int16) - orig_rgba[:, :, 0].astype(np.int16)) >= 14)
    )
    erase_mask |= seed_rim_blue
    eye_unlock_1254 = ctx.get("eye_cover_unlock_1254")
    if eye_unlock_1254 is not None:
        eye_protect = eye_protect & (~eye_unlock_1254)
        erase_mask |= eye_unlock_1254
    skin_1254_safe = match_colors(mat, [SKIN_RGB])
    hair_protect = cv2.erode((hair_raw | skin_1254_safe).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    if eye_unlock_1254 is not None:
        hair_protect |= eye_unlock_1254
    isnet_prob = None
    isnet_p = find_rembg_model(COMFY_ROOT, "isnet-anime.onnx")
    if isnet_p:
        isnet_prob = predict_fg_prob(Image.fromarray(gen_rgb), isnet_p)
    skirt_shield = np.zeros((h, w), dtype=bool)
    if skirt:
        shorts_raw = match_colors(mat, [SHORTS_MAIN_RGB, SHORTS_TRIM_RGB])
        if np.any(shorts_raw):
            sz_sk = cv2.dilate(shorts_raw.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (95, 95))) > 0
            sz_sk[: int(np.where(shorts_raw)[0].min()) + 4, :] = False
            skirt_shield = sz_sk & ((isnet_prob >= 0.45) if isnet_prob is not None else inpaint_1254)
        erase_mask |= (cv2.dilate(shorts_raw.astype(np.uint8), np.ones((11, 11), np.uint8), iterations=1) > 0)

    hair_air = (orig_rgba[:, :, 3] == 0) & (cv2.dilate(hair_raw.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (141, 141))) > 0)
    outside_seeds = (orig_rgba[:, :, 3] == 0) & (~inpaint_1254)
    gen_rgba = remove_white_bg_flood(
        gen_rgb, outside_seeds, hair_air=hair_air, hair_protect=hair_protect,
        skirt_shield=skirt_shield, isnet_prob=isnet_prob, inpaint_mask=inpaint_1254,
    )
    gen_rgba[~inpaint_1254] = 0
    bare_seam = np.zeros_like(hair_raw)
    if topless:
        bra_raw = match_colors(mat, [BRA_MAIN_RGB, BRA_TRIM_RGB])
        bra_close = cv2.morphologyEx(bra_raw.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8)) > 0
        skin_or_glv = match_colors(mat, [SKIN_RGB, GLOVE_MAIN_RGB, GLOVE_CUFF_RGB])
        erase_mask |= ((cv2.dilate(bra_close.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1) > 0) & (~skin_or_glv))
        bare_seam |= inpaint_1254 & (cv2.dilate(bra_close.astype(np.uint8), np.ones((19, 19), np.uint8)) > 0)
    erase_mask &= inpaint_1254  # Never erase pixels where gen_rgba was zeroed by ~inpaint_1254

    fg_cols = [GLOVE_MAIN_RGB, GLOVE_CUFF_RGB, BOOT_MAIN_RGB, BOOT_SOLE_RGB]
    if not topless:
        fg_cols += [BRA_MAIN_RGB, BRA_TRIM_RGB]
    fg_parts = match_colors(mat, fg_cols)
    fg_mask = (orig_rgba[:, :, 3] > 0) & ((~inpaint_1254) | (eye_protect & (~bare_seam)) | fg_parts) & (~erase_mask)

    base_rgba = orig_rgba.copy()
    base_rgba[erase_mask] = 0
    canvas = Image.fromarray(base_rgba, mode="RGBA")
    canvas.alpha_composite(Image.fromarray(gen_rgba, mode="RGBA"))

    # Soften fg_mask seam outside eye_protect to eliminate step artifacts without blurring eyelashes
    fg_alpha = np.where(fg_mask, orig_rgba[:, :, 3], 0).astype(np.float32)
    seam_zone = (cv2.dilate(erase_mask.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0) & fg_mask & (~eye_protect)
    blurred = cv2.GaussianBlur(fg_alpha, (3, 3), 0)
    fg_alpha[seam_zone] = blurred[seam_zone]
    if np.any(bare_seam):
        # Feather 9px boundary where generated bare skin transitions onto original thigh/abs pixels
        bare_edge = (cv2.dilate(bare_seam.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0) & fg_mask & (~fg_parts)
        fg_alpha[bare_edge] = cv2.GaussianBlur(fg_alpha, (9, 9), 0)[bare_edge]
    fg_layer = orig_rgba.copy()
    fg_layer[:, :, 3] = np.clip(fg_alpha, 0, 255).astype(np.uint8)
    canvas.alpha_composite(Image.fromarray(fg_layer, mode="RGBA"))

    cleaned = Image.fromarray(
        clean_trapped_hair_white(
            np.asarray(canvas), orig_rgba, mat,
            erase_mask=erase_mask, inpaint_mask=inpaint_1254,
            topless=topless, skull_zone=skull_1254,
            protect_white_hair=bool(ctx.get("protect_white_hair", False)),
        ),
        mode="RGBA",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cleaned.save(out_path)
    if preview_path:
        dark = Image.new("RGBA", (w, h), (26, 28, 36, 255))
        dark.alpha_composite(cleaned)
        dark.convert("RGB").save(preview_path)


ISNET_ANIME_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-anime.onnx"
BIREFNET_TOONOUT_URL = "https://huggingface.co/sprited/birefnet-toonout-onnx/resolve/main/birefnet-toonout.onnx"
_ORT_CACHE: dict[str, tuple[object, str]] = {}


def find_rembg_model(comfy_dir: str = "", filename: str = "isnet-anime.onnx") -> str | None:
    """Locate an existing ONNX cutout model across ComfyUI or bundled assets."""
    cd = os.path.abspath(comfy_dir) if comfy_dir else COMFY_ROOT
    cb = os.path.dirname(cd)
    stem = os.path.splitext(filename)[0]
    candidates = [
        os.path.join(cb, "models", "rembg", filename),
        os.path.join(cb, "models", "rembg", "models", stem, filename),
        os.path.join(cd, "models", "rembg", filename),
        os.path.join(_HERE, "assets", filename),
    ]
    for c in candidates:
        if os.path.isfile(c) and os.path.getsize(c) > 50_000_000:
            return c
    return None


def _ensure_onnx_model(
    filename: str,
    url: str,
    size_label: str,
    comfy_dir: str = "",
    log=None,
    is_cancelled=None,
) -> str:
    found = find_rembg_model(comfy_dir, filename)
    if found:
        return found
    cd = os.path.abspath(comfy_dir) if comfy_dir else COMFY_ROOT
    cb = os.path.dirname(cd)
    dst = (
        os.path.join(cb, "models", "rembg", filename)
        if os.path.isdir(cb) and os.path.isfile(os.path.join(cd, "main.py"))
        else os.path.join(_HERE, "assets", filename)
    )
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    part = dst + ".part"
    if log:
        log(f"{filename} ({size_label}) 최초 1회 다운로드 중...")
    with urllib.request.urlopen(url, timeout=60) as resp, open(part, "wb") as out_f:
        done = 0
        last = time.monotonic()
        while True:
            if is_cancelled and is_cancelled():
                raise RuntimeError("AI 모델 다운로드가 중지되었습니다.")
            chunk = resp.read(2 * 1024 * 1024)
            if not chunk:
                break
            out_f.write(chunk)
            done += len(chunk)
            if log and time.monotonic() - last >= 1.5:
                log(f"{filename} 다운로드 중... {done / (1024 ** 2):.0f} MB")
                last = time.monotonic()
    os.replace(part, dst)
    return dst


def ensure_isnet_anime_model(comfy_dir: str = "", log=None, is_cancelled=None) -> str:
    """Return path to isnet-anime.onnx, downloading (176 MB) once on first optional AI cleanup."""
    return _ensure_onnx_model("isnet-anime.onnx", ISNET_ANIME_URL, "176 MB", comfy_dir, log, is_cancelled)


def ensure_birefnet_toonout_model(comfy_dir: str = "", log=None, is_cancelled=None) -> str:
    """Return path to birefnet-toonout.onnx (MIT, 929 MB), downloading once on first AI cutout."""
    return _ensure_onnx_model("birefnet-toonout.onnx", BIREFNET_TOONOUT_URL, "929 MB", comfy_dir, log, is_cancelled)


def resolve_sibling_onnx(model_path: str, filename: str) -> str | None:
    """Resolve a companion ONNX cutout model alongside `model_path` or in standard rembg folders."""
    if model_path:
        sib = os.path.join(os.path.dirname(model_path), filename)
        if os.path.isfile(sib) and os.path.getsize(sib) > 50_000_000:
            return sib
    return find_rembg_model("", filename)


def release_ort_cache():
    """Drop cached ONNX Runtime sessions so committed RAM/pagefile returns to the OS."""
    _ORT_CACHE.clear()
    gc.collect()


def _create_ort_session(model_path: str, threads: int = 4):
    import onnxruntime as ort

    so = ort.SessionOptions()
    # Disable ORT's greedy BFCArena so large 1024x1024 models never hoard multi-GB virtual commit alongside ComfyUI
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    so.intra_op_num_threads = max(1, min(threads, os.cpu_count() or 1))
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])
    return sess, sess.get_inputs()[0].name


def _run_ort_raw(inp: np.ndarray, model_path: str, use_sigmoid: bool, cache: bool = True) -> np.ndarray:
    if cache:
        if model_path not in _ORT_CACHE:
            _ORT_CACHE[model_path] = _create_ort_session(model_path, threads=4)
        sess, in_name = _ORT_CACHE[model_path]
        out_raw = sess.run(None, {in_name: inp})[-1][0, 0].astype(np.float32)
    else:
        sess, in_name = _create_ort_session(model_path, threads=2)
        try:
            out_raw = sess.run(None, {in_name: inp})[-1][0, 0].astype(np.float32)
        finally:
            del sess
            gc.collect()
    rmin, rmax = float(out_raw.min()), float(out_raw.max())
    # Apply sigmoid only to raw logits; already-activated [0, 1] models like birefnet-toonout stay linear
    if use_sigmoid and (rmin < -0.05 or rmax > 1.05):
        return 1.0 / (1.0 + np.exp(-np.clip(out_raw, -30.0, 30.0)))
    if rmin >= -0.05 and rmax <= 1.05:
        return np.clip(out_raw, 0.0, 1.0)
    return (out_raw - rmin) / max(1e-6, rmax - rmin)


def _run_ort_isolated(inp: np.ndarray, model_path: str, use_sigmoid: bool) -> np.ndarray:
    """Run heavy ONNX models (e.g. BiRefNet-ToonOut) in a short-lived worker so Windows reclaims 100% of commit memory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        in_p = os.path.join(tmpdir, "in.npy")
        out_p = os.path.join(tmpdir, "out.npy")
        np.save(in_p, inp)
        cmd = [sys.executable, os.path.abspath(__file__), "--ort-infer", model_path, in_p, out_p, "1" if use_sigmoid else "0"]
        res = subprocess.run(cmd, capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if res.returncode != 0:
            err = (res.stderr or res.stdout or "").strip()
            raise RuntimeError(f"ONNX worker failed ({res.returncode}): {err[-400:]}")
        return np.load(out_p)


def predict_fg_prob(
    rgb_im: Image.Image,
    model_path: str,
    std_norm: bool = False,
    use_sigmoid: bool = False,
) -> np.ndarray:
    """Run CPU ONNX segmentation inference on an RGB image and return [0, 1] foreground probability map."""
    w, h = rgb_im.size
    arr = np.asarray(rgb_im.resize((1024, 1024), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    arr = arr - np.array([0.485, 0.456, 0.406], dtype=np.float32)
    if std_norm:
        arr = arr / np.array([0.229, 0.224, 0.225], dtype=np.float32)
    inp = np.transpose(arr, (2, 0, 1))[None, ...]
    if "birefnet" in os.path.basename(model_path).lower():
        prob = _run_ort_isolated(inp, model_path, use_sigmoid)
    else:
        prob = _run_ort_raw(inp, model_path, use_sigmoid, cache=True)
    return cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)


def erase_enclosed_hair_pockets(
    rgb: np.ndarray,
    alpha: np.ndarray,
    fmask: np.ndarray | None = None,
    isnet_prob: np.ndarray | None = None,
    toon_prob: np.ndarray | None = None,
    protected: np.ndarray | None = None,
    check_outer_corners: bool = False,
    min_pure_area: int = 100,
) -> None:
    """Erase white background pockets trapped inside dark hair locks or outer hair/arm corners."""
    h, w = rgb.shape[:2]
    r, g, b = rgb[:, :, 0].astype(np.int16), rgb[:, :, 1].astype(np.int16), rgb[:, :, 2].astype(np.int16)
    mn = np.minimum(np.minimum(r, g), b)
    mx = np.maximum(np.maximum(r, g), b)
    lum = rgb.mean(axis=-1)
    safe_face = (fmask == 0) if fmask is not None else True
    if protected is not None:
        safe_face = safe_face & (~protected)

    is_pure_white = (mn >= 224) & ((mx - mn) <= 12) & ((r - b) <= 8)
    is_cool_pocket = (mn >= 180) & (lum >= 198) & (b >= r - 2) & ((b - r) <= 50)
    ai_low = (isnet_prob < 0.50) if isnet_prob is not None else np.zeros((h, w), dtype=bool)
    pocket_cand = (alpha >= 0.45) & safe_face & ((ai_low & (is_pure_white | is_cool_pocket)) | (is_pure_white & (lum >= 228)))

    ncc, lbl, st, _ = cv2.connectedComponentsWithStats(pocket_cand.astype(np.uint8), connectivity=8)
    for cid in range(1, ncc):
        area = int(st[cid, cv2.CC_STAT_AREA])
        if area < 25:
            continue
        x, y, bw, bh = [int(v) for v in st[cid, :4]]
        if check_outer_corners and y + bh >= h - 4 and int(w * 0.25) <= x <= int(w * 0.72):
            continue
        m = lbl == cid
        touches_side = x <= 1 or x + bw >= w - 1
        touches_wing_bot = (y + bh >= h - 1) and (x + bw <= int(w * 0.22) or x >= int(w * 0.78))
        # Flat studio-white corners wedged between outer hair and bare arm cannot be interior skin glints
        is_outer_corner = (
            check_outer_corners
            and (touches_side or touches_wing_bot)
            and area < 4000
            and float(np.median(mn[m])) >= 248.0
            and float(np.median((mx - mn)[m])) <= 5.0
        )
        if not is_outer_corner:
            # Never hole interior panels where both ToonOut and ISNet strongly predict foreground (e.g. shoulder glints, striped skirts)
            if toon_prob is not None and isnet_prob is not None:
                if float(toon_prob[m].mean()) >= 0.75 and float(isnet_prob[m].mean()) >= 0.75:
                    continue
            if isnet_prob is not None and float(isnet_prob[m].mean()) >= 0.50 and area < min_pure_area:
                continue
        ksize = 11 if is_outer_corner else 15
        ring = (cv2.dilate(m.astype(np.uint8), np.ones((ksize, ksize), np.uint8)) > 0) & (~m) & (alpha >= 0.5)
        rrgb = rgb[ring]
        if not len(rrgb):
            continue
        dark_frac = float((rrgb.mean(axis=-1) < (115 if is_outer_corner else 105)).mean())
        skin_frac = float(((rrgb[:, 0] > 180) & (rrgb[:, 0].astype(int) - rrgb[:, 2].astype(int) >= 12)).mean())
        mean_c = rgb[m].mean(axis=0)
        if is_outer_corner:
            # Guard warm shoulder highlights touching x=0 (`sf ~ 0.62`, `r-b > 2`) while dropping hair/arm corner gaps
            if dark_frac >= 0.15 and skin_frac <= 0.25 and mean_c[2] >= mean_c[0] - 0.8:
                alpha[m] = 0.0
            continue
        if skin_frac <= 0.04 and dark_frac >= 0.22 and mean_c[2] >= mean_c[0] - 2:
            alpha[m] = 0.0


def refine_motion_ai_cutout(
    rgba: np.ndarray,
    model_path: str,
    mat: np.ndarray | None = None,
    skirt: bool = False,
    topless: bool = False,
) -> np.ndarray:
    """Run CPU ONNX BiRefNet-ToonOut + isnet-anime consensus cleanup without eating protected body or white gear."""
    h, w = rgba.shape[:2]
    bg = Image.new("RGBA", (w, h), (255, 255, 255, 255))
    bg.alpha_composite(Image.fromarray(rgba, "RGBA"))
    rgb_im = bg.convert("RGB")
    is_biref = "birefnet" in os.path.basename(model_path).lower()
    fg_prob = predict_fg_prob(rgb_im, model_path, std_norm=is_biref, use_sigmoid=is_biref)
    isnet_prob = fg_prob
    if is_biref:
        isnet_path = resolve_sibling_onnx(model_path, "isnet-anime.onnx")
        if isnet_path:
            isnet_prob = predict_fg_prob(rgb_im, isnet_path)

    protected = np.zeros((h, w), dtype=bool)
    if mat is not None:
        prot_colors = [
            SKIN_RGB, EYE_RGB,
            GLOVE_MAIN_RGB, GLOVE_CUFF_RGB, BOOT_MAIN_RGB, BOOT_SOLE_RGB,
        ]
        if not topless:
            prot_colors += [BRA_MAIN_RGB, BRA_TRIM_RGB]
        if not skirt:
            prot_colors += [SHORTS_MAIN_RGB, SHORTS_TRIM_RGB]
        protected = match_colors(mat, prot_colors)
        # Protect white/silver hair highlights inside baked hair region only where ToonOut does not reject it as floor-shadow haze
        protected = protected | (match_colors(mat, [HAIR_RGB, HAIR_TIE_RGB]) & (isnet_prob >= 0.75) & (fg_prob >= 0.25))

    # Protect white skirt flares where ISNet strongly predicts foreground so ToonOut cannot slice billowing hems
    if skirt and mat is not None:
        skirt_m = match_colors(mat, [SHORTS_MAIN_RGB, SHORTS_TRIM_RGB])
        if np.any(skirt_m):
            skirt_zone = cv2.dilate(skirt_m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (95, 95))) > 0
            skirt_zone[: int(np.where(skirt_m)[0].min()) + 4, :] = False
            protected = protected | (skirt_zone & (isnet_prob >= 0.75))

    rgb = rgba[:, :, :3].astype(np.int16)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    mn = np.minimum(np.minimum(r, g), b)
    mx = np.maximum(np.maximum(r, g), b)
    lum = rgb.mean(axis=-1)

    # Never classify warm peach forehead/face skin highlights (r - b > 10) as neutral studio white or grey floor haze
    is_bg_color = (
        ((mn >= 210) & ((mx - mn) <= 24))
        | ((mn >= 190) & (lum >= 212) & (b >= r - 2) & ((b - r) <= 48))
    ) & ((r - b) <= 10)
    is_floor_haze = (mn >= 135) & ((mx - mn) <= 28) & (fg_prob < 0.25) & ((r - b) <= 10)
    is_pure_white = (mn >= 240) & ((mx - mn) <= 8) & ((r - b) <= 6)
    cur_fg = rgba[:, :, 3] > 20
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0

    # Erase floor shadows / loose bg fringes / low-ToonOut neutral grey floor haze where not body-protected
    erase = cur_fg & (~protected) & ((is_bg_color & (fg_prob < 0.35)) | is_floor_haze)
    alpha[erase] = 0.0

    # Border flood-fill catches edge-connected studio white or floor-haze cleared by ToonOut/ISNet
    work = ((~protected) & ((alpha < 0.08) | (is_bg_color & (fg_prob < 0.995)) | (is_pure_white & (isnet_prob < 0.55)) | is_floor_haze)).astype(np.uint8)
    ff = np.zeros((h + 2, w + 2), np.uint8)
    seeds = [(x, 0) for x in range(0, w, 2)] + [(x, h - 1) for x in range(0, w, 2)] + [(0, y) for y in range(0, h, 2)] + [(w - 1, y) for y in range(0, h, 2)]
    for sx, sy in seeds:
        if work[sy, sx] == 1:
            cv2.floodFill(work, ff, (sx, sy), 2)
    alpha[work == 2] = 0.0

    erase_enclosed_hair_pockets(
        rgba[:, :, :3], alpha, isnet_prob=isnet_prob, toon_prob=fg_prob, protected=protected, check_outer_corners=False, min_pure_area=60,
    )

    res = rgba.copy().astype(np.float32)
    res[:, :, 3] = np.clip(alpha * 255.0, 0.0, 255.0)
    dropped = res[:, :, 3] == 0
    soft_zone = (
        (res[:, :, 3] > 20)
        & is_bg_color
        & (fg_prob < 0.65)
        & (~protected)
        & (cv2.dilate(dropped.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    )
    if np.any(soft_zone):
        factor = np.clip((fg_prob[soft_zone] - 0.30) / 0.35, 0.0, 1.0)
        res[soft_zone, 3] = np.clip(res[soft_zone, 3] * factor, 0.0, 255.0)
    out_u8 = np.clip(res, 0, 255).astype(np.uint8)
    out_u8[out_u8[:, :, 3] == 0] = 0
    return out_u8


def write_dark_preview(out_path: str, preview_path: str):
    """Composite a transparent motion PNG onto dark slate preview canvas."""
    os.makedirs(os.path.dirname(preview_path), exist_ok=True)
    with Image.open(out_path) as im:
        rgba = im.convert("RGBA")
        dark = Image.new("RGBA", rgba.size, (26, 28, 36, 255))
        dark.alpha_composite(rgba)
        dark.convert("RGB").save(preview_path)


def ai_clean_frame_file(
    out_path: str,
    preview_path: str,
    model_path: str,
    style: str = "",
    frame: str = "",
    skirt: bool = False,
    backup_path: str = "",
    topless: bool = False,
    body_type: str = "standard",
    forehead_open: bool = False,
):
    """Backup pre-AI PNG once and apply double-consensus ONNX refinement in place."""
    if backup_path and not os.path.exists(backup_path):
        os.makedirs(os.path.dirname(backup_path), exist_ok=True)
        shutil.copy2(out_path, backup_path)
    src_path = backup_path if (backup_path and os.path.exists(backup_path)) else out_path
    with Image.open(src_path) as im:
        rgba = np.asarray(im.convert("RGBA"))
    h, w = rgba.shape[:2]
    mat = None
    if style and frame:
        mat_p = os.path.join(SEED_ROOT, "_bald_base", f"bald-{frame}-material.png") if style == "_bald_base" else os.path.join(SEED_ROOT, style, f"seed-{style}-{frame}-material.png")
        if os.path.isfile(mat_p):
            with Image.open(mat_p) as m_im:
                mat = np.asarray(m_im.convert("RGB").resize((w, h), Image.Resampling.NEAREST))
            sp_p = os.path.join(SEED_ROOT, "_bald_base", f"bald-{frame}.png") if style == "_bald_base" else os.path.join(SEED_ROOT, style, f"seed-{style}-{frame}.png")
            sp_arr = None
            if os.path.isfile(sp_p):
                with Image.open(sp_p) as sp_im:
                    sp_arr = np.asarray(sp_im.convert("RGBA").resize((w, h), Image.Resampling.NEAREST))
            if forehead_open and sp_arr is not None and style != "_bald_base":
                sp_arr, mat, _ = apply_forehead_base(sp_arr, mat, style, frame)
            slim_px = resolve_slim_px(body_type)
            if slim_px > 0 and sp_arr is not None:
                _, mat = apply_slender_body(sp_arr, mat, slim_px)
    refined = refine_motion_ai_cutout(rgba, model_path, mat=mat, skirt=skirt, topless=topless)
    Image.fromarray(refined, mode="RGBA").save(out_path)
    if preview_path:
        write_dark_preview(out_path, preview_path)


def resolve_motion_frames(
    motion: str,
    items: list[tuple[int, str]],
    hit_small_items: list[tuple[int, str]] | None,
) -> list[tuple[int, str]]:
    """Prepend hit_small-1 for hit_hook_small/big when only frame 2 exists, matching official 71-frame packs."""
    ordered = sorted(items, key=lambda x: x[0])
    if motion in ("hit_hook_small", "hit_hook_big") and [t[0] for t in ordered] == [2] and hit_small_items:
        return [min(hit_small_items, key=lambda x: x[0]), *ordered]
    return ordered


def export_motion_gifs(prev_dir: str, out_dir: str, size: int = 512, duration_ms: int = 240) -> int:
    """Group *_dark.png previews by motion prefix and write animated GIFs for fast flicker/defect review."""
    groups: dict[str, list[tuple[int, str]]] = {}
    for fn in sorted(os.listdir(prev_dir)):
        if not fn.endswith("_dark.png") or "-" not in fn:
            continue
        stem = fn[: -len("_dark.png")]
        motion, order_str = stem.rsplit("-", 1)
        if order_str.isdigit():
            groups.setdefault(motion, []).append((int(order_str), os.path.join(prev_dir, fn)))
    gif_dir = os.path.join(out_dir, "_motion_gifs")
    os.makedirs(gif_dir, exist_ok=True)
    written = 0
    for motion, items in sorted(groups.items()):
        items = resolve_motion_frames(motion, items, groups.get("hit_small"))
        frames_img = [Image.open(p).convert("RGB").resize((size, size), Image.Resampling.LANCZOS) for _, p in items]
        durations = (
            ([duration_ms] * (len(frames_img) - 1) + [840])
            if (motion in ("win", "lose", "goesdown", "backfall", "down_appeal") and len(frames_img) > 1)
            else duration_ms
        )
        frames_img[0].save(
            os.path.join(gif_dir, f"{motion}.gif"),
            save_all=True,
            append_images=frames_img[1:],
            duration=durations,
            loop=0,
        )
        written += 1
    return written


def motion_frame_path(motions_dir: str, frame: str, create_dir: bool = False) -> str:
    """Resolve `<motions_dir>/<motion>/<frame>.png`, falling back to legacy flat `<motions_dir>/<frame>.png` on reads."""
    motion = frame.rsplit("-", 1)[0] if "-" in frame else frame
    nested = os.path.join(motions_dir, motion, f"{frame}.png")
    if create_dir:
        os.makedirs(os.path.join(motions_dir, motion), exist_ok=True)
        return nested
    legacy = os.path.join(motions_dir, f"{frame}.png")
    return nested if os.path.exists(nested) or not os.path.exists(legacy) else legacy


def iter_motion_frame_files(motions_dir: str) -> dict[str, str]:
    """Return `{frame: png_path}` across `<motions>/<motion>/<frame>.png` and legacy flat `<motions>/<frame>.png`."""
    found: dict[str, str] = {}
    if not os.path.isdir(motions_dir):
        return found
    for fn in sorted(os.listdir(motions_dir)):
        if fn.lower().endswith(".png") and "-" in fn[:-4] and not fn.startswith("_"):
            p = os.path.join(motions_dir, fn)
            if os.path.isfile(p):
                found[fn[:-4]] = p
    for sub in sorted(os.listdir(motions_dir)):
        if sub.startswith("_") or sub.startswith("."):
            continue
        sub_dir = os.path.join(motions_dir, sub)
        if not os.path.isdir(sub_dir):
            continue
        for fn in sorted(os.listdir(sub_dir)):
            if fn.lower().endswith(".png") and "-" in fn[:-4] and not fn.startswith("_"):
                p = os.path.join(sub_dir, fn)
                if os.path.isfile(p):
                    found[fn[:-4]] = p
    return found


def list_all_frames(style: str) -> list[str]:
    sdir = os.path.join(SEED_ROOT, style)
    pfx = "bald-" if style == "_bald_base" else f"seed-{style}-"
    frames = []
    for fn in sorted(os.listdir(sdir)):
        if fn.startswith(pfx) and fn.endswith(".png") and not fn.endswith("-material.png"):
            frames.append(fn[len(pfx) : -4])
    return frames


def run_split_frame(
    args,
    colors: dict,
    fr: str,
    work_prefix: str,
    ref_fn: str,
    head_ref_fn: str,
    anchor_p1: str = "",
    anchor_p2: str = "",
) -> tuple[str, str, str, dict, float, float]:
    """Run 2-pass motion generation: Pass 1 (bald body/outfit) then Pass 2 (cropped head/hair)."""
    _, _, _, ctx = prepare_inputs(
        args.style, fr, args.skirt, work_prefix,
        skirt_rgb=colors["skirt_rgb"], match_outfit=args.match_outfit,
        hair_prompt=args.hair_prompt, eye_rgb=colors["eye_rgb"],
        cuff_rgb=colors["cuff_rgb"], glove_rgb=colors["glove_rgb"],
        boot_rgb=colors["boot_rgb"], topless=args.topless,
        body_type=getattr(args, "body_type", "standard"),
        shorts_rgb=colors["shorts_rgb"], trim_rgb=colors["trim_rgb"],
        sole_rgb=colors["sole_rgb"], extra_prompt=getattr(args, "extra", ""),
        split_passes=True,
        hair_part=getattr(args, "hair_part", ""),
        hair_sub=getattr(args, "hair_sub", ""),
        hair_back=getattr(args, "hair_back", ""),
        hair_bangs=getattr(args, "hair_bangs", ""),
        hair_autonomy=getattr(args, "hair_autonomy", "auto"),
    )
    sp = ctx["split"]
    stem = f"seed-{args.style}-{fr}"

    # Pass 1: Body + outfit (topless / skirt / waistband) with zero hair tokens or Canny
    t0 = time.perf_counter()
    if sp["p1_has_work"]:
        b1_fn = f"{work_prefix}_{stem}_p1_base.png"
        m1_fn = f"{work_prefix}_{stem}_p1_mask.png"
        c1_fn = f"{work_prefix}_{stem}_p1_canny.png"
        Image.fromarray(sp["p1_base"]).save(os.path.join(COMFY_INPUT, b1_fn))
        Image.fromarray(sp["p1_soft"], mode="L").save(os.path.join(COMFY_INPUT, m1_fn))
        Image.fromarray(sp["p1_canny"]).save(os.path.join(COMFY_INPUT, c1_fn))
        p1_out = run_comfy(
            b1_fn, m1_fn, c1_fn, ref_fn, fr, args,
            has_eyes=ctx["has_eyes"], anchor_fn="" if fr == "idle-1" else anchor_p1,
            pass_mode="body",
        )
        with Image.open(p1_out) as im1:
            pass1_rgb = np.asarray(im1.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS))
    else:
        pass1_rgb = sp["p1_base"].copy()
    t_p1 = time.perf_counter() - t0
    new_anc_p1 = anchor_p1
    if fr == "idle-1" and sp["p1_has_work"]:
        p1_anc_p = os.path.join(COMFY_INPUT, f"{work_prefix}_p1_anchor_src.png")
        Image.fromarray(pass1_rgb).save(p1_anc_p)
        new_anc_p1 = stage_ip_ref_square(p1_anc_p, f"{work_prefix}_p1_anchor.png")

    # Pass 2: Cropped head/hair pass composited cleanly back onto locked Pass 1 body
    t1 = time.perf_counter()
    p2_base = pass1_rgb.copy()
    patch = sp["p2_hair_patch"]
    p2_base[patch] = sp["p2_hair_seed_rgb"][patch]
    p2_canny_body = cv2.Canny(cv2.cvtColor(pass1_rgb, cv2.COLOR_RGB2GRAY), 80, 180)
    p2_canny = np.where(sp["p2_hair_zone"], sp["p2_canny_hair"], p2_canny_body)
    p2_canny_rgb = np.stack([p2_canny] * 3, axis=-1)

    x0, y0, x1, y1 = _crop_box_64(sp["p2_soft"] > 0, pad=96, min_sz=512, img_sz=1024)
    cw, ch = x1 - x0, y1 - y0
    # Run Pass 2 at SDXL-native ~1024 resolution so head/eyes/hair render crisp linework instead of 512x512 mush
    up_sc = 1024.0 / float(max(cw, ch)) if max(cw, ch) < 960 else 1.0
    up_w = min(1024, max(64, int(round(cw * up_sc / 64.0)) * 64))
    up_h = min(1024, max(64, int(round(ch * up_sc / 64.0)) * 64))
    b2_fn = f"{work_prefix}_{stem}_p2_base.png"
    m2_fn = f"{work_prefix}_{stem}_p2_mask.png"
    c2_fn = f"{work_prefix}_{stem}_p2_canny.png"
    b2_im = Image.fromarray(p2_base[y0:y1, x0:x1])
    m2_im = Image.fromarray(sp["p2_soft"][y0:y1, x0:x1], mode="L")
    c2_im = Image.fromarray(p2_canny_rgb[y0:y1, x0:x1])
    if (up_w, up_h) != (cw, ch):
        b2_im = b2_im.resize((up_w, up_h), Image.Resampling.LANCZOS)
        m2_im = m2_im.resize((up_w, up_h), Image.Resampling.BILINEAR)
        c2_up = np.asarray(c2_im.resize((up_w, up_h), Image.Resampling.BILINEAR))
        c2_im = Image.fromarray(np.where(c2_up >= 64, 255, 0).astype(np.uint8))
    b2_im.save(os.path.join(COMFY_INPUT, b2_fn))
    m2_im.save(os.path.join(COMFY_INPUT, m2_fn))
    c2_im.save(os.path.join(COMFY_INPUT, c2_fn))
    p2_out = run_comfy(
        b2_fn, m2_fn, c2_fn, head_ref_fn or ref_fn, fr, args,
        has_eyes=ctx["has_eyes"], anchor_fn="" if fr == "idle-1" else anchor_p2,
        pass_mode="hair", seed_hair_match=ctx["seed_hair_match"],
    )
    with Image.open(p2_out) as im2:
        p2_crop = np.asarray(im2.convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS))
    t_p2 = time.perf_counter() - t1

    hair_tgt_rgb = _infer_hair_rgb(args.hair_prompt)
    is_neutral_hair = hair_tgt_rgb is not None and (max(hair_tgt_rgb) - min(hair_tgt_rgb)) <= 22
    h_clamp_str = 0.90 if is_neutral_hair else 0.78
    chroma_targets = [
        (sp["p2_chroma_mask"][y0:y1, x0:x1], sp["p2_chroma_seed"], h_clamp_str, True, False),
        (sp["p2_tie_chroma_mask"][y0:y1, x0:x1], sp["p2_tie_chroma_seed"], 0.92, False, False),
    ]
    if any(np.any(mc) and np.any(sm) for mc, sm, _, _, _ in chroma_targets):
        seed_lab = cv2.cvtColor(sp["p2_hair_seed_rgb"], cv2.COLOR_RGB2LAB)
        crop_lab = cv2.cvtColor(p2_crop, cv2.COLOR_RGB2LAB).astype(np.float32)
        l_ch = crop_lab[:, :, 0]
        hair_seed = sp["p2_chroma_seed"]
        hair_ab = (
            float(np.median(seed_lab[hair_seed, 1])),
            float(np.median(seed_lab[hair_seed, 2])),
        ) if np.any(hair_seed) else None
        # Preserve pure black ink and pure studio white while locking silver highlights & dark hair chroma
        l_lo, l_hi = (22.0, 251.0) if is_neutral_hair else (35.0, 248.0)
        ink_w = np.clip((l_ch - l_lo) / 22.0, 0.0, 1.0) * np.clip((l_hi - l_ch) / 10.0, 0.0, 1.0)
        for cm_crop, s_mask, strength, blur_mask, skip_if_hair in chroma_targets:
            if not (np.any(cm_crop) and np.any(s_mask)):
                continue
            mid_s = s_mask & (seed_lab[:, :, 0] >= 50) & (seed_lab[:, :, 0] <= 235)
            eff_s = mid_s if np.any(mid_s) else s_mask
            tgt_a = float(np.median(seed_lab[eff_s, 1]))
            tgt_b = float(np.median(seed_lab[eff_s, 2]))
            eff_cm = cm_crop
            if is_neutral_hair and blur_mask:
                # Clamp hyper-yellow SDXL highlights strictly inside hair mask (never warm peach forehead/ear skin!)
                tie_ex = cv2.dilate(sp["p2_tie_chroma_mask"][y0:y1, x0:x1].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                hair_c_roi = cv2.dilate(eff_cm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                eff_cm = eff_cm | (hair_c_roi & (sp["p2_soft"][y0:y1, x0:x1] > 40) & (crop_lab[:, :, 2] >= 166.0) & (~tie_ex))
                # Never bleach warm peach/highlight skin pixels to neutral grey/white when target hair is black/silver
                skin_warm_px = (crop_lab[:, :, 0] >= 132.0) & (crop_lab[:, :, 1] >= 129.0) & (crop_lab[:, :, 2] >= 130.0) & (crop_lab[:, :, 2] <= 162.0)
                eff_cm = eff_cm & (~skin_warm_px)
            if skip_if_hair and hair_ab is not None and np.hypot(tgt_a - hair_ab[0], tgt_b - hair_ab[1]) > 30.0:
                eff_cm = cm_crop & (np.hypot(crop_lab[:, :, 1] - hair_ab[0], crop_lab[:, :, 2] - hair_ab[1]) >= 26.0)
            w_raw = np.where(eff_cm, strength, 0.0).astype(np.float32)
            w_ab = (cv2.GaussianBlur(w_raw, (7, 7), 0) if blur_mask else w_raw) * ink_w
            if is_neutral_hair and blur_mask:
                w_ab[skin_warm_px] = 0.0
            crop_lab[:, :, 1] = crop_lab[:, :, 1] * (1.0 - w_ab) + tgt_a * w_ab
            crop_lab[:, :, 2] = crop_lab[:, :, 2] * (1.0 - w_ab) + tgt_b * w_ab
        p2_crop = cv2.cvtColor(np.clip(crop_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)

    alpha_crop = (np.clip(sp["p2_soft"][y0:y1, x0:x1].astype(np.float32) / 140.0, 0.0, 1.0))[:, :, None]
    merged = pass1_rgb.copy()
    merged[y0:y1, x0:x1] = np.clip(
        p2_crop.astype(np.float32) * alpha_crop + merged[y0:y1, x0:x1].astype(np.float32) * (1.0 - alpha_crop),
        0, 255,
    ).astype(np.uint8)
    merged_path = os.path.join(COMFY_INPUT, f"{work_prefix}_{stem}_merged.png")
    Image.fromarray(merged).save(merged_path)

    new_anc_p2 = anchor_p2
    if fr == "idle-1":
        p2_anc_p = os.path.join(COMFY_INPUT, f"{work_prefix}_p2_anchor_src.png")
        Image.fromarray(merged[y0:y1, x0:x1]).save(p2_anc_p)
        new_anc_p2 = stage_ip_ref_square(p2_anc_p, f"{work_prefix}_p2_anchor.png")

    return merged_path, new_anc_p1, new_anc_p2, ctx, t_p1, t_p2


def _has_hair_part_asset(name: str) -> bool:
    return bool(name) and os.path.isfile(os.path.join(SEED_ROOT, "_hair_parts", name, f"hair-{name}-idle-1.png"))


_MODULAR_BACK_RULES = (
    ("back_twinbraid", ("twin braid", "twin braids", "double braid", "double braids", "braided pigtails", "pigtail braids", "two braids")),
    ("back_braid", ("braid", "braided", "french braid", "single braid", "side braid")),
    ("back_two_side_up", ("two-side up", "two side up", "half twin", "half-twin")),
    ("back_twintail", ("twintail", "twin tail", "twin-tail", "pigtail", "twin drill", "drill hair")),
    ("back_half_up", ("half up", "half-up")),
    ("back_low_pony", ("low pony", "low-pony", "low ponytail", "nape pony")),
    ("back_ponytail", ("ponytail", "pony tail", "high pony", "side pony", "short pony")),
    ("back_twin_bun", ("twin bun", "twin buns", "double bun", "double buns", "two bun", "twin odango", "double odango", "odango")),
    ("back_bun", ("hair bun", "single bun", "high bun", "top bun", "topknot", "top knot", "chignon")),
    ("back_wolf", ("wolf cut", "wolf_cut", "wolfcut", "mullet", "shaggy")),
    ("back_bob", ("bob", "chin-length", "chin length")),
    ("back_medium", ("medium hair", "medium length", "medium-length", "shoulder-length", "shoulder length", "collarbone", "medium")),
    ("back_very_long", ("very long", "waist-length", "waist length", "thigh-length", "hip-length", "extra long", "extra-long")),
    ("back_long", ("long hair", "hime")),
    ("slickback_base", ("slicked back", "slick back", "slickback", "pixie", "very short", "buzz", "cropped", "short hair")),
)
_MODULAR_BANGS_RULES = (
    ("bangs_hime", ("hime cut", "hime", "blunt sidelocks", "princess cut", "hime locks")),
    ("bangs_center", ("center part", "center-part", "centre part", "curtain bangs", "middle part", "middle-part", "m-shaped bangs")),
    ("bangs_blunt", ("blunt bangs", "straight bangs", "full bangs", "heavy bangs", "thick bangs", "flat bangs")),
    ("bangs_one_eye", ("hair over one eye", "one eye covered", "one-eye bangs", "one eye bangs", "peekaboo bangs", "bangs over one eye")),
    ("bangs_sideswept", ("side-swept", "side swept", "sideswept", "swept bangs", "diagonal bangs", "asymmetrical bangs", "side bangs")),
    ("bangs_messy", ("messy bangs", "spiky bangs", "layered bangs", "wispy bangs", "choppy bangs", "feathered bangs", "shaggy bangs", "hair between eyes")),
    ("bangs_sidelocks", ("sidelocks", "side locks", "face-framing", "face framing", "cheek locks", "long side hair")),
    ("bangs_parted", ("parted bangs", "split bangs")),
)
_MODULAR_BARE_KEYS = (
    "forehead", "swept back", "slicked back", "slick back", "slickback", "hair pulled back", "bangs pinned back",
)


def infer_modular_hair(hair_prompt: str, full_text: str = "") -> tuple[str, str]:
    """Infer (_bald_base) modular (back_part, bangs_part) from hair prompt; returns ('', '') if assets missing."""
    if not os.path.isfile(os.path.join(SEED_ROOT, "_bald_base", "bald-idle-1.png")):
        return "", ""
    hlow = (hair_prompt or "").lower()
    low = (full_text or hair_prompt or "").lower()

    back = ""
    for name, keys in _MODULAR_BACK_RULES:
        if any(k in hlow or k in low for k in keys):
            back = name
            break
        if name == "back_bun" and re.search(r"\bbun\b", hlow or low):
            back = name
            break
        if name == "back_long" and re.search(r"\blong\b", hlow):
            back = name
            break
        if name == "slickback_base" and re.search(r"\bshort\b", hlow):
            back = name
            break
    if not back:
        back = "back_long"
    if not _has_hair_part_asset(back):
        return "", ""

    if "no bangs" in hlow:
        bangs = ""
    else:
        bangs = next((name for name, keys in _MODULAR_BANGS_RULES if any(k in hlow for k in keys)), None)
        if bangs is None:
            bangs = "" if any(k in hlow for k in _MODULAR_BARE_KEYS) else "bangs_parted"
    if bangs and bangs != "__none__" and not _has_hair_part_asset(bangs):
        bangs = ""
    return back, bangs


def main():
    args = parse_args()
    hb, hbg, hsb = _normalize_modular_args(
        getattr(args, "hair_part", ""), getattr(args, "hair_sub", ""),
        getattr(args, "hair_back", ""), getattr(args, "hair_bangs", ""),
    )
    args.hair_back = hb
    args.hair_bangs = hbg
    args.hair_part = hb
    args.hair_sub = hsb
    sync_program_loras()
    frames = order_frames_anchor_first(list_all_frames(args.style) if args.frames == ["all"] else args.frames)
    os.makedirs(args.out_dir, exist_ok=True)
    prev_dir = os.path.join(args.out_dir, "_dark_preview")
    os.makedirs(prev_dir, exist_ok=True)

    work_prefix = f"bbauto_{args.style}"
    ref_fn = ""
    head_ref_fn = ""
    if args.ref_image:
        assert os.path.exists(args.ref_image), f"Missing --ref-image: {args.ref_image}"
        ref_fn = stage_ip_ref_square(args.ref_image, f"{work_prefix}_ref.png")
        if getattr(args, "split_passes", False) or getattr(args, "hair_part", "") or getattr(args, "hair_bangs", "") or getattr(args, "hair_sub", ""):
            hp_crop = 0.46 if any(k in (args.hair_prompt or "").lower() for k in ("very long", "waist", "hip", "long hair")) else 0.35
            head_ref_fn = stage_head_crop_ref(args.ref_image, f"{work_prefix}_headref.png", crop_frac=hp_crop)
    anchor_arg = getattr(args, "anchor_ref", "")
    anchor_fn = ""
    if anchor_arg and anchor_arg.lower() != "none":
        assert os.path.exists(anchor_arg), f"Missing --anchor-ref: {anchor_arg}"
        anchor_fn = stage_ip_ref_square(anchor_arg, f"{work_prefix}_anchor.png")

    colors = resolve_outfit_colors(args)
    anc_p1, anc_p2 = anchor_fn, ""
    for i, fr in enumerate(frames, 1):
        out_png = motion_frame_path(args.out_dir, fr, create_dir=True)
        prev_png = os.path.join(prev_dir, f"{fr}_dark.png")
        if args.skip_existing and os.path.exists(out_png):
            print(f"[{i}/{len(frames)}] Skip existing {fr}", flush=True)
            continue
        if getattr(args, "split_passes", False) or getattr(args, "hair_part", "") or getattr(args, "hair_bangs", "") or getattr(args, "hair_sub", ""):
            gen_path, anc_p1, anc_p2, ctx, t_p1, t_p2 = run_split_frame(
                args, colors, fr, work_prefix, ref_fn, head_ref_fn, anc_p1, anc_p2,
            )
            composite_output(ctx, gen_path, args.skirt, out_png, prev_png, topless=args.topless)
            print(f"[{i}/{len(frames)}] Saved {out_png} (split p1={t_p1:.1f}s p2={t_p2:.1f}s)", flush=True)
            continue
        idle_p = motion_frame_path(args.out_dir, "idle-1")
        if anchor_arg.lower() != "none" and not anchor_fn and fr != "idle-1" and os.path.isfile(idle_p):
            anchor_fn = stage_ip_ref_square(idle_p, f"{work_prefix}_anchor.png")
        base_fn, mask_fn, canny_fn, ctx = prepare_inputs(
            args.style,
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
            body_type=getattr(args, "body_type", "standard"),
            shorts_rgb=colors["shorts_rgb"],
            trim_rgb=colors["trim_rgb"],
            sole_rgb=colors["sole_rgb"],
            extra_prompt=getattr(args, "extra", ""),
        )
        cur_anchor = "" if fr == "idle-1" else anchor_fn
        gen_path = run_comfy(base_fn, mask_fn, canny_fn, ref_fn, fr, args, has_eyes=ctx["has_eyes"], anchor_fn=cur_anchor)
        composite_output(ctx, gen_path, args.skirt, out_png, prev_png, topless=args.topless)
        print(f"[{i}/{len(frames)}] Saved {out_png}", flush=True)

    if not args.no_gif:
        n_gif = export_motion_gifs(prev_dir, args.out_dir)
        print(f"Saved {n_gif} motion GIFs to {os.path.join(args.out_dir, '_motion_gifs')}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "--ort-infer":
        _, _, _mpath, _inp_p, _out_p, _sig = sys.argv
        _prob = _run_ort_raw(np.load(_inp_p), _mpath, _sig == "1", cache=False)
        np.save(_out_p, _prob)
    else:
        main()
