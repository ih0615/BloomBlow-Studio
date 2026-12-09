"""End-to-end automated BloomBlow motion-frame generator (the-seed + ComfyUI motion LoRA + pixel composite)."""

import argparse
import gc
import http.client
import json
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


def recolor_part(img: np.ndarray, mask: np.ndarray, target_rgb: tuple[int, int, int]) -> np.ndarray:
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

    bottom_txt = skirt_prompt or str(ref_parts.get("bottom") or "")
    trim_rgb = _infer_secondary_color(bottom_txt, shorts_rgb or skirt_rgb)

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


def _extract_tie_color(hair_prompt: str) -> str:
    """Return explicit ribbon/tie color name from hair prompt (e.g. 'white' from 'white ribbon')."""
    hp = (hair_prompt or "").lower()
    m = re.search(r"\b([a-z]+)\s+(?:hair\s+)?(?:ribbons?|bows?|hairbands?|hair\s+ties?|ties?)\b", hp)
    if m and m.group(1) in CLOTH_COLOR_ALIASES:
        return m.group(1)
    return ""


def _infer_hair_rgb(hair_prompt: str) -> tuple[int, int, int] | None:
    hp = (hair_prompt or "").lower()
    if any(k in hp for k in ("multicolor", "rainbow", "two-tone", "two tone", "gradient", "ombre")):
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
    if _has_textured_hair_prompt(hp) or _is_one_side_up_prompt(hp) or any(
        k in hp
        for k in (
            "blunt",
            "hime",
            "drill",
            "two-side up",
            "two side up",
            "half twin",
            "half-twin",
            "half up",
            "half-up",
        )
    ):
        return False
    is_twin_word = any(k in hp for k in ("twintail", "twin tail", "pigtail", "twin braid", "double braid", "twin bun", "double bun", "two bun"))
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
    if any(k in hp for k in ("pony", "braid", "bun", "odango")) or is_twin_word:
        return False
    if st == "bob":
        return "bob" in hp and "long" not in hp
    if st == "short":
        return ("short" in hp or "bob" in hp or not hp) and "long" not in hp
    if st == "long":
        return "long" in hp
    if st == "medium":
        return not any(k in hp for k in ("long hair", "very long", "waist-length", "short hair"))
    return False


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
) -> tuple[str, str, str, dict]:
    stem = f"seed-{style}-{frame}"
    sprite_path = os.path.join(SEED_ROOT, style, f"{stem}.png")
    mat_path = os.path.join(SEED_ROOT, style, f"{stem}-material.png")
    if not os.path.exists(sprite_path) or not os.path.exists(mat_path):
        raise FileNotFoundError(f"Missing {stem} sprite/material in {SEED_ROOT}/{style}")

    size = 1280
    sc_k = size / 1024.0
    def _ks(val: int) -> int:
        return max(3, int(round(val * sc_k)) | 1)

    with Image.open(sprite_path) as im_s, Image.open(mat_path) as im_m:
        orig_1254 = np.asarray(im_s.convert("RGBA"))
        mat_1254 = np.asarray(im_m.convert("RGB"))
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
    seed_hair_match = _seed_style_matches_hair(style, hair_prompt)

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
        elif has_seed_ties:
            crown_lock = hair_raw_edge & head_band & (up_proj >= crown_d - 14.0 * sc_k) & (np.abs(side_proj) <= 32.0 * sc_k)
            hair_exp[head_band & (up_proj > max_seed_up + 68.0 * sc_k)] = False
            if is_one_side_up:
                active_one_side_sign = (1.0 if float(np.median(side_proj[tie_raw])) >= 0.0 else -1.0) if np.any(tie_raw) else one_side_sign
        else:
            # Lock narrow center apex height while keeping skull ceiling snug (+14px) so only twin/side tufts flare
            crown_lock = hair_raw_edge & head_band & (up_proj >= crown_d - 12.0 * sc_k) & (np.abs(side_proj) <= 18.0 * sc_k)
            hair_exp[head_band & (up_proj > crown_d + 16.0 * sc_k)] = False
            if is_twin_up or is_one_side_up:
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
        if is_one_side_up and (active_one_side_sign is not None):
            # Keep untied front temple & forehead snug (25px halo, no empty-space dome) so IP-Adapter
            # cannot spawn a tie on the front crown, while leaving the tied ponytail side wide open.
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

    # Preserve interior bang strand Canny near face skin unless prompt asks for a different bang/silhouette style
    canny_edges = cv2.Canny(gray_work, 80, 180)
    keep_bangs = not (
        is_twin_tails
        or _has_textured_hair_prompt(hp_low)
        or any(k in hp_low for k in ("blunt", "hime", "drill", "side up", "side-up", "side-swept", "parted"))
    )
    face_bangs = (
        (cv2.erode(hair_raw.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        & (cv2.dilate(skin_raw.astype(np.uint8), np.ones((_ks(65), _ks(65)), np.uint8)) > 0)
        if keep_bangs
        else np.zeros_like(hair_raw)
    )
    if seed_hair_match:
        canny_erase = np.zeros_like(hair_raw)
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
    thigh_protect = skin_core & (~skirt_mask)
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


def order_frames_anchor_first(frames: list[str]) -> list[str]:
    """Ensure 'idle-1' runs first when present so it can anchor subsequent frames."""
    return ["idle-1", *[f for f in frames if f != "idle-1"]] if "idle-1" in frames else list(frames)


def run_comfy(base_fn: str, mask_fn: str, canny_fn: str, ref_fn: str, frame: str, args, has_eyes: bool = True, anchor_fn: str = "") -> str:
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
    if not any(k in hp_low for k in ("blue", "cyan", "teal", "aqua", "navy", "azure", "indigo")):
        neg += ", blue hair"
    if any(k in hp_low for k in ("black", "dark", "brunette")) and not any(k in hp_low for k in ("silver", "grey", "gray", "white", "ash")):
        neg += ", silver hair, grey hair, gray hair, white hair"
    # Replace non-Danbooru 'silver ash' modifier with standard silver/grey tag across illust and motion
    hair_pos = normalize_hair_prompt(hair_pos)
    if _has_textured_hair_prompt(hp_low):
        hair_pos = re.sub(
            r"\b(?:wavy|curly|fluffy|messy)\s+hair\b|\bringlets\b",
            lambda m: m.group(0) if ":" in m.group(0) else f"({m.group(0)}:1.30)",
            hair_pos,
            flags=re.IGNORECASE,
        )
        if "straight" not in hp_low:
            neg += ", straight hair, flat hair"
    tied_keys = ("ponytail", "twin", "tied", "bun", "side up", "side-up", "half up", "half-up", "pigtail", "updo", "drill")
    if not any(k in hp_low for k in tied_keys):
        hair_pos += ", hair down, loose hair"
        neg += ", ponytail, high ponytail, side ponytail, twin tails, tied hair, hair tie, hairband, hair ribbon, red ribbon"
    else:
        has_rib = any(k in hp_low for k in ("ribbon", "bow", "hairband", "hair tie"))
        if not has_rib:
            neg += ", hair ribbon, hair bow, ribbon, bow"
        else:
            tie_col = _extract_tie_color(hair_pos)
            if tie_col:
                hair_pos = re.sub(
                    rf"\b{re.escape(tie_col)}\s+(?:hair\s+)?(?:ribbon|bow|hairband|hair\s+tie)s?\b",
                    r"(\g<0>:1.25)",
                    hair_pos,
                    flags=re.IGNORECASE,
                )
                white_fam = {"white", "silver", "grey", "gray"}
                skip_rib = white_fam if tie_col in white_fam else {tie_col}
                for stray in ("red", "white", "black", "pink", "blue", "yellow", "green", "purple"):
                    if stray not in skip_rib:
                        neg += f", {stray} ribbon"
            elif not any(k in hp_low for k in ("white", "silver", "white tie", "white ribbon", "hairband")):
                neg += ", white hairband, white hair tie, white ribbon"
        if not any(k in (hp_low + " " + (getattr(args, "extra", "") or "").lower()) for k in ("hairband", "headband")):
            neg += ", hairband, headband"
        if _is_one_side_up_prompt(hp_low):
            if re.search(r"\bone[- ]side up\b", hair_pos, flags=re.IGNORECASE):
                hair_pos = re.sub(r"\bone[- ]side up\b", lambda m: m.group(0) if ":" in m.group(0) else f"({m.group(0)}:1.25)", hair_pos, flags=re.IGNORECASE)
            else:
                hair_pos += ", (one side up:1.25)"
            neg += ", symmetrical hair, two-side up, twin tails, twintails, pigtails, double bun"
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

    free_hair = ("twintail" in hp_low or "twin tail" in hp_low or any(k in hp_low for k in ("drill", "blunt", "hime", "side up", "side-up", "half up", "half-up", "pigtail")))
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

    prefix = f"BloomBlowAutoTmp/{frame}"
    wf = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "animagine-xl-3.1.safetensors"}},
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
            "model": ["2", 0], "seed": args.seed, "steps": 28, "cfg": 6.5,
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
    if primary_ip:
        if topless and (not ref_is_topless):
            # Use style transfer only when ref wears a bra/top so raised arms never project a bra band across chest
            ip_wt_type, ip_w, ip_end_at = "style transfer", min(args.ip_weight, 0.35), 0.62
        elif topless:
            ip_wt_type, ip_w, ip_end_at = "linear", args.ip_weight, 0.80
        else:
            ip_wt_type, ip_w, ip_end_at = "linear", args.ip_weight, 0.85
        ip_combine = getattr(args, "ip_combine", "concat")
        wf["20"] = {"class_type": "IPAdapterModelLoader", "inputs": {"ipadapter_file": "ip-adapter-plus_sdxl_vit-h.safetensors"}}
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
    is_near_white = ((min_c >= min_bg) & ((max_c - min_c) <= 18) & (warm_diff <= 12) & (~shield)).astype(np.uint8)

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
        gen_rgb, outside_seeds, hair_air=hair_air, skirt_shield=skirt_shield,
        isnet_prob=isnet_prob, inpaint_mask=inpaint_1254,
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

    is_bg_color = ((mn >= 210) & ((mx - mn) <= 24)) | ((mn >= 190) & (lum >= 212) & (b >= r - 2) & ((b - r) <= 48))
    is_pure_white = (mn >= 240) & ((mx - mn) <= 8) & ((r - b) <= 6)
    cur_fg = rgba[:, :, 3] > 20
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0

    # Erase floor shadows / loose bg fringes where background color AND primary AI agree, never inside protected body regions
    erase = cur_fg & is_bg_color & (fg_prob < 0.35) & (~protected)
    alpha[erase] = 0.0

    # Border flood-fill catches edge-connected studio white cleared by isnet even when ToonOut stays confident
    work = ((~protected) & ((alpha < 0.08) | (is_bg_color & (fg_prob < 0.995)) | (is_pure_white & (isnet_prob < 0.55)))).astype(np.uint8)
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
        mat_p = os.path.join(SEED_ROOT, style, f"seed-{style}-{frame}-material.png")
        if os.path.isfile(mat_p):
            with Image.open(mat_p) as m_im:
                mat = np.asarray(m_im.convert("RGB").resize((w, h), Image.Resampling.NEAREST))
            slim_px = resolve_slim_px(body_type)
            sp_p = os.path.join(SEED_ROOT, style, f"seed-{style}-{frame}.png")
            if slim_px > 0 and os.path.isfile(sp_p):
                with Image.open(sp_p) as sp_im:
                    sp_arr = np.asarray(sp_im.convert("RGBA").resize((w, h), Image.Resampling.NEAREST))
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
    frames = []
    for fn in sorted(os.listdir(sdir)):
        if fn.startswith(f"seed-{style}-") and fn.endswith(".png") and not fn.endswith("-material.png"):
            frames.append(fn[len(f"seed-{style}-") : -4])
    return frames


def main():
    args = parse_args()
    sync_program_loras()
    frames = order_frames_anchor_first(list_all_frames(args.style) if args.frames == ["all"] else args.frames)
    os.makedirs(args.out_dir, exist_ok=True)
    prev_dir = os.path.join(args.out_dir, "_dark_preview")
    os.makedirs(prev_dir, exist_ok=True)

    work_prefix = f"bbauto_{args.style}"
    ref_fn = ""
    if args.ref_image:
        assert os.path.exists(args.ref_image), f"Missing --ref-image: {args.ref_image}"
        ref_fn = stage_ip_ref_square(args.ref_image, f"{work_prefix}_ref.png")
    anchor_arg = getattr(args, "anchor_ref", "")
    anchor_fn = ""
    if anchor_arg and anchor_arg.lower() != "none":
        assert os.path.exists(anchor_arg), f"Missing --anchor-ref: {anchor_arg}"
        anchor_fn = stage_ip_ref_square(anchor_arg, f"{work_prefix}_anchor.png")

    colors = resolve_outfit_colors(args)
    for i, fr in enumerate(frames, 1):
        out_png = motion_frame_path(args.out_dir, fr, create_dir=True)
        prev_png = os.path.join(prev_dir, f"{fr}_dark.png")
        if args.skip_existing and os.path.exists(out_png):
            print(f"[{i}/{len(frames)}] Skip existing {fr}", flush=True)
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
