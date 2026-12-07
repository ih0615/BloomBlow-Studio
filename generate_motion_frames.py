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
    p.add_argument("--split-passes", action="store_true", help="Experimental 2-pass split: bald body/outfit pass first, cropped head/hair pass second")
    p.add_argument("--hair-part", default="", help="Optional separated main hair-part folder or name under _hair_parts/ aligned to --style body")
    p.add_argument("--hair-sub", default="", help="Optional sub hair attachment pack overlaid onto main hair (e.g. side_up, bun, two_side_up_sub)")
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
    """Select colored iris pixels (green/blue, incl. 1px AA rim) while leaving sclera, lashes, and warm skin untouched."""
    eye_box = cv2.dilate(match_colors(mat, [EYE_RGB]).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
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
) -> dict | None:
    """Compute head-oriented skull center, crown projection, and up/front unit axes even on tilted/fallen poses."""
    if not np.any(hair_raw) or not np.any(skin_raw):
        return None
    eye_raw = match_colors(mat_work, [EYE_RGB])
    face_anchor = eye_raw if np.any(eye_raw) else ((cv2.dilate(skin_raw.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & hair_raw)
    if not np.any(face_anchor):
        return None
    fy, fx = np.where(face_anchor)
    fc = np.array([float(fx.mean()), float(fy.mean())])
    hy, hx = np.where(hair_raw)
    pts = np.column_stack([hx.astype(np.float32), hy.astype(np.float32)])
    skull = pts[np.linalg.norm(pts - fc, axis=1) <= 95.0]
    if len(skull) < 20:
        return None
    sc = skull.mean(axis=0)
    sy, sx = np.where(skin_raw)
    spts = np.column_stack([sx.astype(np.float32), sy.astype(np.float32)])
    sd = np.linalg.norm(spts - sc, axis=1)
    fskin = spts[sd <= 75.0].mean(axis=0) if np.any(sd <= 75.0) else fc
    u_up = sc - fskin
    n_up = float(np.linalg.norm(u_up))
    if n_up < 1e-4:
        u_up = np.array([0.0, -1.0], dtype=np.float32)
    else:
        u_up = (u_up / n_up).astype(np.float32)
    u_side = np.array([-u_up[1], u_up[0]], dtype=np.float32)
    if float(np.dot(fc - sc, u_side)) < 0.0:
        u_side = -u_side
    crown_d = float(np.percentile((skull - sc) @ u_up, 98))
    wide_skull = pts[np.linalg.norm(pts - fc, axis=1) <= 145.0]
    max_seed_up = float(np.percentile((wide_skull - sc) @ u_up, 99.5)) if len(wide_skull) else crown_d
    return {
        "sc": sc,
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


def _seed_style_matches_hair(style: str, hair_prompt: str) -> bool:
    """Return True when the chosen seed style already animates the target hair silhouette."""
    st = (style or "").strip().lower()
    hp = (hair_prompt or "").strip().lower()
    if any(k in hp for k in ("blunt", "hime", "drill", "two-side up", "two side up", "half twin", "half-twin", "half up", "half-up")):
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


def load_or_init_anchors(style: str, anchors_path: str = "") -> tuple[dict, str]:
    """Load `<SEED_ROOT>/_anchors/<style>.json` (or anchors_path), auto-filling missing frames cleanly."""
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
    if frame.startswith(("getup-1", "getup-2", "goesdown-", "canvas_rise-4", "lose-4", "hit_body-1")) or ang >= 28.0:
        return "prone"
    return "upright"


def load_standalone_sub_pack(sub_dir: str) -> dict:
    """Load standalone `<group>_L/R.png` + `meta.json` sprites generated under `assets/the-seed/_sub_parts/<name>`."""
    sd = sub_dir if os.path.isdir(sub_dir) else os.path.join(SEED_ROOT, "_sub_parts", sub_dir)
    with open(os.path.join(sd, "meta.json"), encoding="utf-8") as mf:
        meta = json.load(mf)
    groups = {}
    for grp, info in meta.items():
        g_entry = {"ang_0": float(info["ang_0"])}
        for side in ("L", "R"):
            with Image.open(os.path.join(sd, f"{grp}_{side}.png")) as ir, Image.open(os.path.join(sd, f"{grp}_{side}-material.png")) as im:
                g_entry[side] = (
                    np.asarray(ir.convert("RGBA")),
                    np.asarray(im.convert("RGB")),
                    (float(info[side][0]), float(info[side][1])),
                )
        groups[grp] = g_entry
    return {"default": "upright" if "upright" in groups else next(iter(groups)), "groups": groups}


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
    ang = float(frame_anchors.get("ang", templates.get("ang_0", 5.0)))
    grp = select_sub_pose_group(frame, ang) if ("groups" in templates and frame) else templates.get("default", "upright")
    tpl = templates["groups"].get(grp) if "groups" in templates else templates
    da = ang - float(tpl["ang_0"])

    eye_m = match_colors(base_mat, [EYE_RGB])
    hair_m = match_colors(base_mat, [HAIR_RGB])
    face_left = (frame == "hit_hook_big-2") or (
        np.any(eye_m) and np.any(hair_m) and float(np.where(eye_m)[1].mean()) < float(np.where(hair_m)[1].mean()) - 15.0
    )
    under_side = "L" if face_left else "R"
    over_side = "R" if face_left else "L"
    face_body = cv2.dilate(
        match_colors(base_mat, [SKIN_RGB, EYE_RGB, BRA_MAIN_RGB, BRA_TRIM_RGB, GLOVE_MAIN_RGB, GLOVE_CUFF_RGB]).astype(np.uint8),
        np.ones((5, 5), np.uint8),
    ) > 0

    main_h = match_colors(base_mat, [HAIR_RGB]) & (base_rgba[:, :, 3] > 128)
    main_rgb = base_rgba[:, :, :3].astype(np.float32) / 255.0
    main_lum = 0.299 * main_rgb[:, :, 0] + 0.587 * main_rgb[:, :, 1] + 0.114 * main_rgb[:, :, 2]
    body_h = main_h & (main_lum >= 0.22) & (main_lum <= 0.68)
    if not np.any(body_h):
        body_h = main_h
    main_hair_rgb = tuple(int(v) for v in np.median(base_rgba[body_h, :3], axis=0)) if np.any(body_h) else None

    def _warp(side: str, w_mid: float, scale: float) -> tuple[np.ndarray, np.ndarray]:
        pr, pm, (px, py) = tpl[side]
        hx, hy = frame_anchors[f"high_{side}"]
        mx, my = frame_anchors[f"mid_{side}"]
        tx, ty = hx * (1.0 - w_mid) + mx * w_mid, hy * (1.0 - w_mid) + my * w_mid
        rot = da if side == "R" else -da
        M = cv2.getRotationMatrix2D((px, py), rot, scale)
        M[0, 2] += tx - px
        M[1, 2] += ty - py
        wr = cv2.warpAffine(pr, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        wm = cv2.warpAffine(pm, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=(0, 0, 0))
        keep = match_colors(wm, [HAIR_RGB, HAIR_TIE_RGB]) & (wr[:, :, 3] > 60) & (~face_body)
        wr_c = np.where(keep[:, :, None], wr, 0)
        wm_c = np.where(keep[:, :, None], wm, 0)
        if main_hair_rgb is not None:
            sub_h_m = match_colors(wm_c, [HAIR_RGB]) & keep
            wr_c = recolor_part(wr_c, sub_h_m, main_hair_rgb, spec_strength=0.22)
        return wr_c, wm_c

    w_u = 0.25 if grp == "upright" else 0.55
    w_o = 0.85 if grp == "upright" else 0.55
    return _warp(under_side, w_u, r_scale), _warp(over_side, w_o, l_scale)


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
) -> tuple[str, str, str, dict]:
    stem = f"seed-{style}-{frame}"
    sprite_path = os.path.join(SEED_ROOT, style, f"{stem}.png")
    mat_path = os.path.join(SEED_ROOT, style, f"{stem}-material.png")
    if not os.path.exists(sprite_path) or not os.path.exists(mat_path):
        raise FileNotFoundError(f"Missing {stem} sprite/material in {SEED_ROOT}/{style}")

    size = 1024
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

    # White background composite at SDXL native 1024 resolution
    white = Image.new("RGBA", (size, size), (255, 255, 255, 255))
    white.paste(Image.fromarray(rgba_work, mode="RGBA"), (0, 0), Image.fromarray(rgba_work, mode="RGBA"))
    rgb_work = np.asarray(white.convert("RGB"))

    hair_raw, hair_clean, eye_protect, has_open_eye = build_face_hair_masks(mat_work)
    shorts_raw = _filter_min_area(match_colors(mat_work, [SHORTS_MAIN_RGB, SHORTS_TRIM_RGB]), 50)
    bra_raw = match_colors(mat_work, [BRA_MAIN_RGB, BRA_TRIM_RGB])
    boots_raw = _filter_min_area(match_colors(mat_work, [BOOT_MAIN_RGB, BOOT_SOLE_RGB]), 200)
    skin_raw = match_colors(mat_work, [SKIN_RGB])
    opaque = rgba_work[:, :, 3] > 128
    # Use alpha silhouette (not material != 0) so black closed eyes/mouths/outlines stay solid inside body_solid
    body_solid = cv2.morphologyEx((opaque & ~hair_raw).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0

    hp_low = hair_prompt.lower()
    has_seed_ties = np.any(match_colors(mat_work, [HAIR_TIE_RGB]))
    is_twin_tails = ("twintail" in hp_low or "twin tail" in hp_low or ("twin" in hp_low and "braid" not in hp_low))
    is_twin_up = is_twin_tails or any(k in hp_low for k in ("two-side up", "two side up", "half twin", "half-twin", "half up", "half-up", "pigtail"))
    is_tied_up = is_twin_up or any(k in hp_low for k in ("pony", "bun", "updo"))
    seed_hair_match = _seed_style_matches_hair(style, hair_prompt)

    if seed_hair_match:
        # Preserve frame-by-frame animated seed silhouette using a tight halo instead of wide empty-space hair expansion
        hair_exp = cv2.dilate(hair_clean.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)), iterations=1) > 0
    else:
        # Asymmetric hair growth: cv2.dilate shifts toward opposite side of kernel center (top half -> down, right half -> left)
        k_round = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (109, 109))
        hair_exp = cv2.dilate(hair_clean.astype(np.uint8), k_round, iterations=1) > 0
        k_left = np.zeros((95, 121), np.uint8)
        k_left[35:, 50:] = 1  # stretches up and leftward behind head
        hair_exp |= cv2.dilate(hair_clean.astype(np.uint8), k_left, iterations=1) > 0
        if any(k in hp_low for k in ("long", "twin", "drill", "tail", "side up", "side-up", "pigtail")):
            # Allow long hair / twintails / two-side-up tails to grow downward & backward behind torso
            k_tail = np.zeros((281, 241), np.uint8)
            k_tail[:145, 95:] = 1
            hair_exp |= cv2.dilate(hair_clean.astype(np.uint8), k_tail, iterations=1) > 0
        if is_tied_up:
            k_up = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (75, 75))
            hair_exp |= cv2.dilate(hair_clean.astype(np.uint8), k_up, iterations=1) > 0

    head_info = _compute_head_hair_frame(mat_work, hair_raw, skin_raw)
    crown_lock = np.zeros_like(hair_raw)
    twin_tuft_mask = np.zeros_like(hair_raw)
    twin_tie_mask = np.zeros_like(hair_raw)
    if (not seed_hair_match) and (head_info is not None):
        sc, u_up, u_side = head_info["sc"], head_info["u_up"], head_info["u_side"]
        crown_d, max_seed_up = head_info["crown_d"], head_info["max_seed_up"]
        ys_g, xs_g = np.mgrid[0:size, 0:size].astype(np.float32)
        dx_g, dy_g = xs_g - float(sc[0]), ys_g - float(sc[1])
        head_band = (dx_g * dx_g + dy_g * dy_g) <= (175.0 ** 2)
        up_proj = dx_g * float(u_up[0]) + dy_g * float(u_up[1])
        side_proj = dx_g * float(u_side[0]) + dy_g * float(u_side[1])
        hair_raw_edge = hair_raw & (~(cv2.erode(hair_raw.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0))
        if not is_tied_up:
            # Preserve rounded top-of-head Canny edge & give generous headroom so crown never flattens against mask roof
            crown_lock = hair_raw_edge & head_band & (up_proj >= crown_d - 12.0) & (np.abs(side_proj) <= 45.0)
            hair_exp[head_band & (up_proj > crown_d + 24.0)] = False
            if any(k in hp_low for k in ("very long", "waist", "hip", "long hair")):
                # Give long hair an oriented trailing corridor behind back/neck so tilted poses reach waist length
                hair_exp |= _ellipse_mask((size, size), sc - 175.0 * u_up - 75.0 * u_side, u_up, u_side, 215.0, 85.0)
        elif has_seed_ties:
            crown_lock = hair_raw_edge & head_band & (up_proj >= crown_d - 12.0) & (np.abs(side_proj) <= 32.0)
            hair_exp[head_band & (up_proj > max_seed_up + 20.0)] = False
        else:
            # Lock skull crown height while anchoring symmetric fixed-height tufts above head
            crown_lock = hair_raw_edge & head_band & (up_proj >= crown_d - 10.0) & (np.abs(side_proj) <= 26.0)
            max_up = 30.0 if is_twin_up else 36.0
            hair_exp[head_band & (up_proj > crown_d + max_up)] = False
            hair_exp[head_band & (np.abs(side_proj) <= 22.0) & (up_proj > crown_d + 6.0)] = False
            if is_twin_up:
                c1 = sc - 42.0 * u_side + (crown_d + 0.0) * u_up
                c2 = sc + 30.0 * u_side + (crown_d + 0.0) * u_up
                u_t1 = (-0.82 * u_side + 0.57 * u_up)
                v_t1 = np.array([-u_t1[1], u_t1[0]], dtype=np.float32)
                u_t2 = (0.76 * u_side + 0.65 * u_up)
                v_t2 = np.array([-u_t2[1], u_t2[0]], dtype=np.float32)
                twin_tuft_mask = (
                    _ellipse_mask((size, size), c1, u_t1, v_t1, 22.0, 11.0)
                    | _ellipse_mask((size, size), c2, u_t2, v_t2, 18.0, 9.0)
                ) & head_band & (~body_solid)
                hair_exp |= twin_tuft_mask
                hair_exp[head_band & (up_proj > crown_d + max_up)] = False
                if "ribbon" in hp_low or "bow" in hp_low:
                    r1 = sc - 30.0 * u_side + (crown_d - 2.0) * u_up
                    r2 = sc + 22.0 * u_side + (crown_d - 1.0) * u_up
                    twin_tie_mask = (
                        _ellipse_mask((size, size), r1, u_side, u_up, 8.0, 6.0)
                        | _ellipse_mask((size, size), r2, u_side, u_up, 7.0, 5.0)
                    ) & (~skin_raw) & (~body_solid) & (~hair_raw)

    gloves_raw = _filter_min_area(match_colors(mat_work, [GLOVE_MAIN_RGB, GLOVE_CUFF_RGB]), 80)
    glove_shield = cv2.dilate(gloves_raw.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)), iterations=1) > 0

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
        # Seed shaded hair color & ribbon ties inside fixed-height tuft guides to stabilize crown height
        tuft_col = np.array(hair_rgb, dtype=np.uint8) if hair_rgb is not None else np.median(base_for_inpaint[hair_raw], axis=0).astype(np.uint8)
        fill_t = twin_tuft_mask & (~hair_raw) & (~skin_raw) & (~gloves_raw)
        base_for_inpaint[fill_t] = tuft_col
        if np.any(twin_tie_mask):
            eff_tie = tie_rgb or _infer_secondary_color(hp_low, tuple(int(v) for v in tuft_col)) or (238, 238, 240)
            base_for_inpaint[twin_tie_mask] = np.array(eff_tie, dtype=np.uint8)

    # Preserve interior bang strand Canny near face skin unless prompt asks for a different bang/silhouette style
    canny_edges = cv2.Canny(gray_work, 80, 180)
    keep_bangs = not (is_twin_tails or any(k in hp_low for k in ("blunt", "hime", "drill", "side up", "side-up")))
    face_bangs = (
        (cv2.erode(hair_raw.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        & (cv2.dilate(skin_raw.astype(np.uint8), np.ones((65, 65), np.uint8)) > 0)
        if keep_bangs
        else np.zeros_like(hair_raw)
    )
    if seed_hair_match:
        canny_erase = np.zeros_like(hair_raw)
    else:
        canny_erase = (cv2.dilate(hair_clean.astype(np.uint8), np.ones((9, 9), np.uint8), iterations=1) > 0) & (~eye_protect) & (~face_bangs) & (~crown_lock)

    eye_box_protect = cv2.dilate(match_colors(mat_work, [EYE_RGB]).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    bare_body_mask = np.zeros_like(hair_raw)
    bra_full = np.zeros_like(hair_raw)
    if topless and np.any(bra_raw):
        bra_shield = gloves_raw | boots_raw | eye_box_protect | (np.zeros_like(hair_raw) if skirt else shorts_raw)
        # MORPH_CLOSE captures internal mat==(0,0,0) seam/outline pixels inside the bra
        bra_full = (cv2.morphologyEx(bra_raw.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8)) > 0) & (~bra_shield)
        bra_zone = (cv2.dilate(bra_full.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & (~bra_shield)
        inpaint_mask |= bra_zone
        bare_body_mask |= bra_zone
        bra_clean_m = bra_full | ((cv2.dilate(bra_full.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (~skin_raw) & (~hair_raw) & (~bra_shield))
        skin_med = np.median(base_for_inpaint[skin_raw], axis=0).astype(np.uint8) if np.any(skin_raw) else np.array([242, 198, 174], dtype=np.uint8)
        bra_halo = cv2.dilate(bra_clean_m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        telea_src = base_for_inpaint.copy()
        telea_src[bra_halo & (~skin_raw)] = skin_med
        telea_out = cv2.inpaint(telea_src, bra_clean_m.astype(np.uint8) * 255, 11, cv2.INPAINT_TELEA)
        base_for_inpaint[bra_clean_m] = telea_out[bra_clean_m]
        canny_erase |= cv2.dilate(bra_full.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0

    skirt_mask = np.zeros_like(hair_raw)
    if skirt:
        k_sk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49))
        shorts_exp = cv2.dilate(shorts_raw.astype(np.uint8), k_sk, iterations=1) > 0
        k_down = np.zeros((65, 33), np.uint8)
        k_down[32:, :] = 1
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
        # Close shorts horizontally across thighs so dark inseam/crotch splits never leak into skirt base
        closed_sk = cv2.morphologyEx(lower_shorts.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((21, 55), np.uint8)) > 0
        thigh_below = skin_raw & (~wb_plane) & (cv2.dilate(lower_shorts.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
        skirt_paint = (lower_shorts | (closed_sk & (~thigh_below))) & (~upper_protect)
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
        # Keep waistband Canny structure intact; erase all lower shorts/inseam Canny inside skirt area
        canny_erase |= (cv2.dilate(lower_shorts.astype(np.uint8), np.ones((11, 11), np.uint8), iterations=1) > 0)
    else:
        skirt_paint = np.zeros_like(hair_raw)
        waistband_keep = np.zeros_like(hair_raw)

    if np.any(twin_tie_mask):
        canny_erase |= twin_tie_mask
    canny_edges[canny_erase] = 0
    if np.any(twin_tie_mask):
        tie_ring = twin_tie_mask & (~(cv2.erode(twin_tie_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))
        canny_edges[tie_ring] = 175
    canny_rgb = np.stack([canny_edges] * 3, axis=-1)
    skin_core = (cv2.erode(skin_raw.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (~hair_clean) & (~bare_body_mask)
    thigh_protect = skin_core & (~skirt_mask)
    inpaint_mask = (inpaint_mask & ((~eye_protect) | bare_body_mask)) & (~eye_box_protect) & (~thigh_protect)
    soft_mask = cv2.GaussianBlur(np.where(inpaint_mask, 255, 0).astype(np.uint8), (9, 9), 0)
    # Keep 100% denoise inside narrow hair strands, skirt & bare-body zones, leaving a smooth feather ramp along eye_box_protect seams
    eye_seam = cv2.dilate(eye_box_protect.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    if seed_hair_match:
        # Moderate (~0.58) effective hair denoise keeps animated seed ponytail/bangs locked while finishing anime shading
        hair_soft_val = 165
        hair_mask_only = inpaint_mask & (~skirt_mask) & (~bare_body_mask)
        soft_mask[hair_mask_only] = np.minimum(soft_mask[hair_mask_only], hair_soft_val)
        soft_mask[hair_clean & (~eye_seam)] = hair_soft_val
    else:
        soft_mask[hair_clean & (~eye_seam)] = 255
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

    ctx = {
        "orig_1254": orig_1254,
        "mat_1254": mat_1254,
        "inpaint_mask_768": inpaint_mask,
        "has_eyes": has_open_eye,
        "seed_hair_match": seed_hair_match,
    }
    if split_passes:
        hair_only = hair_clean & (~eye_box_protect) & (~gloves_raw) & (~bra_raw) & (~shorts_raw) & (~boots_raw)
        neck_overlap = hair_only & (cv2.dilate((skin_raw | bra_raw).astype(np.uint8), np.ones((21, 21), np.uint8)) > 0)
        p1_base = base_for_inpaint.copy()
        # Restore body pixels over hair_tint, wipe exterior hair to studio white, and TELEA-fill hair over skin/neck
        restore_non_hair = hair_tint & (~hair_only)
        p1_base[restore_non_hair] = rgb_work[restore_non_hair]
        if topless and np.any(bra_clean_m):
            p1_base[bra_clean_m & restore_non_hair] = telea_out[bra_clean_m & restore_non_hair]
        p1_base[hair_only & (~neck_overlap)] = 255
        if np.any(neck_overlap):
            skin_src = p1_base.copy()
            skin_halo = cv2.dilate(neck_overlap.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            skin_med_p1 = np.median(p1_base[skin_raw], axis=0).astype(np.uint8) if np.any(skin_raw) else np.array([242, 198, 174], dtype=np.uint8)
            skin_src[skin_halo & (~skin_raw) & (~bra_raw)] = skin_med_p1
            neck_fill = cv2.inpaint(skin_src, neck_overlap.astype(np.uint8) * 255, 11, cv2.INPAINT_TELEA)
            p1_base[neck_overlap] = neck_fill[neck_overlap]

        body_inpaint = bare_body_mask | skirt_mask
        if topless and np.any(neck_overlap):
            body_inpaint = body_inpaint | (cv2.dilate(neck_overlap.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (~eye_box_protect) & (~gloves_raw)
        p1_inpaint = body_inpaint & ((~eye_protect) | bare_body_mask) & (~eye_box_protect) & (~thigh_protect)
        p1_soft = cv2.GaussianBlur(np.where(p1_inpaint, 255, 0).astype(np.uint8), (9, 9), 0)
        if np.any(skirt_paint):
            p1_soft[(cv2.erode(skirt_paint.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (~eye_seam) & (~gloves_raw)] = 245
        if skirt and np.any(waistband_keep):
            wb_l = waistband_keep & (~eye_seam) & (~gloves_raw)
            p1_soft[wb_l] = np.minimum(p1_soft[wb_l], 115)
        if topless and np.any(bra_full):
            p1_soft[bra_full & (~gloves_raw)] = 255
        p1_soft[(thigh_protect | eye_box_protect | gloves_raw | hair_only) & (~body_inpaint)] = 0
        p1_soft[eye_box_protect | gloves_raw | thigh_protect] = 0

        p1_canny = cv2.Canny(cv2.cvtColor(p1_base, cv2.COLOR_RGB2GRAY), 80, 180)
        p1_canny_erase = (cv2.dilate(hair_only.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (~eye_protect)
        if skirt and np.any(lower_shorts):
            p1_canny_erase |= (cv2.dilate(lower_shorts.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0)
        if topless and np.any(bra_full):
            p1_canny_erase |= cv2.dilate(bra_full.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
        p1_canny[p1_canny_erase] = 0

        if hair_part or hair_sub:
            layers: list[tuple[np.ndarray, np.ndarray]] = []
            if hair_sub:
                hs_u_dir = hair_sub if os.path.isdir(hair_sub) else os.path.join(SEED_ROOT, "_hair_parts", hair_sub)
                u_r = os.path.join(hs_u_dir, f"hair-sub_under-{frame}.png")
                u_m = os.path.join(hs_u_dir, f"hair-sub_under-{frame}-material.png")
                if os.path.isfile(u_r) and os.path.isfile(u_m):
                    with Image.open(u_r) as im_ur, Image.open(u_m) as im_um:
                        layers.append((
                            np.asarray(im_ur.convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)),
                            np.asarray(im_um.convert("RGB").resize((size, size), Image.Resampling.NEAREST)),
                        ))
            if hair_part:
                hp_rgba_p, hp_mat_p = _resolve_hair_part_files(hair_part, frame)
                with Image.open(hp_rgba_p) as im_hr, Image.open(hp_mat_p) as im_hm:
                    layers.append((
                        np.asarray(im_hr.convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)),
                        np.asarray(im_hm.convert("RGB").resize((size, size), Image.Resampling.NEAREST)),
                    ))
            else:
                base_h_mask = match_colors(mat_work, [HAIR_RGB, HAIR_TIE_RGB])
                base_h_rgba = np.where(base_h_mask[:, :, None], rgba_work, 0)
                base_h_mat = np.where(base_h_mask[:, :, None], mat_work, 0)
                layers.append((base_h_rgba, base_h_mat))
            if hair_sub:
                hs_rgba_p, hs_mat_p = _resolve_hair_part_files(hair_sub, frame)
                with Image.open(hs_rgba_p) as im_sr, Image.open(hs_mat_p) as im_sm:
                    layers.append((
                        np.asarray(im_sr.convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)),
                        np.asarray(im_sm.convert("RGB").resize((size, size), Image.Resampling.NEAREST)),
                    ))
            part_rgba_1024 = np.zeros((size, size, 4), dtype=np.uint8)
            part_mat_1024 = np.zeros((size, size, 3), dtype=np.uint8)
            for lay_rgba, lay_mat in layers:
                lay_keep = match_colors(lay_mat, [HAIR_RGB, HAIR_TIE_RGB]) & (lay_rgba[:, :, 3] > 90)
                part_rgba_1024[lay_keep] = lay_rgba[lay_keep]
                part_mat_1024[lay_keep] = lay_mat[lay_keep]
            part_hair_raw = match_colors(part_mat_1024, [HAIR_RGB, HAIR_TIE_RGB]) & (part_rgba_1024[:, :, 3] > 90)
            head_bang_allow = cv2.dilate(hair_clean.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
            part_hair_clean = part_hair_raw & (~eye_box_protect) & (~gloves_raw) & (~(body_solid & (~head_bang_allow)))
            part_exp = cv2.dilate(part_hair_clean.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 0
            part_region = part_hair_clean | (part_exp & (~body_solid) & (~glove_shield))
            p2_inpaint = part_region & (~eye_box_protect) & (~thigh_protect) & (~gloves_raw) & (~(body_inpaint & (~part_hair_clean)))
            ctx["inpaint_mask_768"] = inpaint_mask | (part_region & (~eye_box_protect) & (~thigh_protect) & (~gloves_raw))
            ctx["seed_hair_match"] = False

            part_white_bg = Image.new("RGBA", (size, size), (255, 255, 255, 255))
            part_rgba_masked = part_rgba_1024.copy()
            part_rgba_masked[~part_hair_clean] = 0
            part_white_bg.alpha_composite(Image.fromarray(part_rgba_masked, mode="RGBA"))
            part_rgb = np.asarray(part_white_bg.convert("RGB"))
            part_canny = cv2.Canny(cv2.cvtColor(part_rgb, cv2.COLOR_RGB2GRAY), 80, 180)
            part_canny[~(cv2.dilate(part_hair_clean.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)] = 0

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
            if tie_rgb is not None:
                p2_seed_rgb = recolor_part(p2_seed_rgb, match_colors(part_mat_1024, [HAIR_TIE_RGB]) & part_hair_clean, tie_rgb)

            # Full mask/denoise repaints cut-and-paste hair parts without 8x8 VAE latent ghosting
            p2_val = 255
            p2_soft = cv2.GaussianBlur(np.where(p2_inpaint, 255, 0).astype(np.uint8), (9, 9), 0)
            p2_soft[part_hair_clean & (~eye_seam) & (~gloves_raw)] = p2_val
            p2_soft[eye_box_protect | thigh_protect | gloves_raw | (body_inpaint & (~part_hair_clean))] = 0
            p2_hair_patch = (part_hair_clean | ((cv2.dilate(part_hair_clean.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (~skin_raw))) & p2_inpaint
            p2_canny_src = part_canny
            p2_hair_zone_out = part_region
            tie_guard = cv2.dilate((match_colors(part_mat_1024, [HAIR_TIE_RGB]) & part_hair_clean).astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
            p2_chroma_mask = (cv2.dilate(part_tint_mask.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & p2_inpaint & (~tie_guard) & (~skin_raw) & (~gloves_raw) & (~eye_box_protect) if hair_rgb is not None else np.zeros_like(part_hair_clean)
            p2_chroma_seed = part_tint_mask & (~tie_guard) if hair_rgb is not None else np.zeros_like(part_hair_clean)
        else:
            p2_inpaint = hair_inpaint_only & (~eye_box_protect) & (~thigh_protect) & (~gloves_raw) & (~(body_inpaint & (~hair_clean)))
            p2_soft = cv2.GaussianBlur(np.where(p2_inpaint, 255, 0).astype(np.uint8), (9, 9), 0)
            if seed_hair_match:
                p2_soft[p2_inpaint] = np.minimum(p2_soft[p2_inpaint], 165)
                p2_soft[hair_clean & (~eye_seam) & (~gloves_raw)] = 165
            else:
                p2_soft[hair_clean & (~eye_seam) & (~gloves_raw)] = 255
            p2_soft[eye_box_protect | thigh_protect | gloves_raw | (body_inpaint & (~hair_clean))] = 0

            p2_hair_patch = np.zeros_like(hair_only)
            p2_hair_patch[hair_tint & p2_inpaint] = True
            if np.any(twin_tuft_mask):
                p2_hair_patch |= (twin_tuft_mask & p2_inpaint)
            if np.any(twin_tie_mask):
                p2_hair_patch |= (twin_tie_mask & p2_inpaint)
            p2_seed_rgb = base_for_inpaint
            p2_canny_src = canny_edges
            p2_hair_zone_out = hair_inpaint_only
            p2_chroma_mask = np.zeros_like(hair_only)
            p2_chroma_seed = np.zeros_like(hair_only)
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
    if not any(k in hp_low for k in ("blue", "cyan", "teal", "aqua", "navy", "azure", "indigo")):
        neg += ", blue hair"
    if any(k in hp_low for k in ("black", "dark", "brunette")) and not any(k in hp_low for k in ("silver", "grey", "gray", "white", "ash")):
        neg += ", silver hair, grey hair, gray hair, white hair"
    # Replace non-Danbooru 'silver ash' modifier with standard silver/grey tag across illust and motion
    hair_pos = normalize_hair_prompt(hair_pos)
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
    if not has_eyes:
        hair_pos += ", hair over eyes, bangs covering eyes"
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
    lora_str = min(args.lora_strength, 0.48) if topless else args.lora_strength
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
        pos = (
            f"bloomblow_motion, 1girl, female boxer, facing right, side view, {motion_tag}, "
            f"{hair_pos}{eye_txt}{pos_extras}, vibrant colors, crisp dark outline, simple background, white background"
        )
        neg = (
            "lowres, bad anatomy, extra arms, blurry, watermark, text, photorealistic, 3d, "
            "chromatic aberration, color fringing, white outline, blue outline, sticker, "
            "(boxing shorts, pleated skirt, sports bra, boxing gloves, boots:1.15)"
        )
        if not any(k in hp_low for k in ("blue", "cyan", "teal", "aqua", "navy", "azure", "indigo")):
            neg += ", blue hair"
        if any(k in hp_low for k in ("black", "dark", "brunette")) and not any(k in hp_low for k in ("silver", "grey", "gray", "white", "ash")):
            neg += ", silver hair, grey hair, white hair"
        if not has_eyes:
            neg += ", eyes, open eyes, wide-eyed, red eyes, pupils"
        lora_str = args.lora_strength
        has_part = bool(getattr(args, "hair_part", "") or getattr(args, "hair_sub", ""))
        denoise_val = min(args.denoise, (0.64 if has_part else (0.85 if seed_hair_match else 1.0)) if has_eyes else (0.68 if has_part else 0.92))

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
        if pass_mode == "hair":
            ip_wt_type, ip_w, ip_end_at = "linear", min(args.ip_weight, 0.42), 0.78
        elif topless:
            # Always use style transfer on topless so raised gloves/arms in fighting ref never project a white band across chest
            ip_wt_type, ip_w, ip_end_at = "style transfer", min(args.ip_weight, 0.36 if ref_is_topless else 0.35), 0.62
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


def remove_white_bg_flood(rgb: np.ndarray, outside_seeds: np.ndarray, hair_air: np.ndarray | None = None) -> np.ndarray:
    max_c = rgb.max(axis=-1).astype(np.int16)
    min_c = rgb.min(axis=-1).astype(np.int16)
    warm_diff = rgb[:, :, 0].astype(np.int16) - rgb[:, :, 2].astype(np.int16)
    is_near_white = ((min_c >= 238) & ((max_c - min_c) <= 18) & (warm_diff <= 10)).astype(np.uint8)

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

    lum = rgb.mean(axis=-1)
    alpha = np.where(ext_bg, 0, 255).astype(np.uint8)
    fringe = (cv2.dilate(ext_bg.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) == 1) & (~ext_bg)
    if hair_air is not None:
        hair_fringe = (cv2.dilate(ext_bg.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) == 1) & (~ext_bg) & hair_air
        fringe |= hair_fringe & ((max_c - min_c) <= 28) & (lum > 190)
    rgba = np.dstack([rgb, alpha]).astype(np.float32)

    soft = fringe & (lum > 185) & ((max_c - min_c) <= 32)
    if np.any(soft):
        a = np.clip((255.0 - lum[soft]) / 95.0, 0.0, 1.0)
        keep = a >= 0.12
        rgb_s = rgba[soft, :3].copy()
        rgb_s[~keep] = 0.0
        a_k = a[keep, None]
        rgb_s[keep] = np.clip((rgb_s[keep] - (1.0 - a_k) * 255.0) / a_k, 0.0, 255.0)
        rgba[soft, :3] = rgb_s
        rgba[soft, 3] = np.where(keep, np.clip(a * 255.0, 0.0, 255.0), 0.0)

    return np.clip(rgba, 0, 255).astype(np.uint8)


def clean_trapped_hair_white(
    rgba: np.ndarray,
    orig_rgba: np.ndarray,
    mat: np.ndarray,
    erase_mask: np.ndarray | None = None,
    inpaint_mask: np.ndarray | None = None,
    topless: bool = False,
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
        if med_mn < (253 if in_shorts_z else 250) or med_chr > (1 if in_shorts_z else 3):
            continue
        ring = (cv2.dilate(comp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (~comp)
        if not np.any(ring):
            continue
        outline_or_air = float(((lum[ring] < 165) | (rgba[ring, 3] < 80) | protected[ring]).mean())
        col_hair = float(((lum[ring] >= 165) & ((mx[ring] - mn[ring]) >= 18) & (~protected[ring])).mean())
        if col_hair < 0.35 and outline_or_air >= (0.45 if in_shorts_z else 0.25):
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

    with Image.open(gen_path) as im_g:
        gen_rgb = np.asarray(im_g.convert("RGB").resize((w, h), Image.Resampling.LANCZOS))

    hair_raw, erase_mask, eye_protect, _ = build_face_hair_masks(mat)
    hair_air = (orig_rgba[:, :, 3] == 0) & (cv2.dilate(hair_raw.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (141, 141))) > 0)
    outside_seeds = (orig_rgba[:, :, 3] == 0) & (~inpaint_1254)
    gen_rgba = remove_white_bg_flood(gen_rgb, outside_seeds, hair_air)
    gen_rgba[~inpaint_1254] = 0
    bare_seam = np.zeros_like(hair_raw)
    if skirt:
        shorts_raw = match_colors(mat, [SHORTS_MAIN_RGB, SHORTS_TRIM_RGB])
        erase_mask |= (cv2.dilate(shorts_raw.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0)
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
            topless=topless,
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
    b2_fn = f"{work_prefix}_{stem}_p2_base.png"
    m2_fn = f"{work_prefix}_{stem}_p2_mask.png"
    c2_fn = f"{work_prefix}_{stem}_p2_canny.png"
    Image.fromarray(p2_base[y0:y1, x0:x1]).save(os.path.join(COMFY_INPUT, b2_fn))
    Image.fromarray(sp["p2_soft"][y0:y1, x0:x1], mode="L").save(os.path.join(COMFY_INPUT, m2_fn))
    Image.fromarray(p2_canny_rgb[y0:y1, x0:x1]).save(os.path.join(COMFY_INPUT, c2_fn))
    p2_out = run_comfy(
        b2_fn, m2_fn, c2_fn, head_ref_fn or ref_fn, fr, args,
        has_eyes=ctx["has_eyes"], anchor_fn="" if fr == "idle-1" else anchor_p2,
        pass_mode="hair", seed_hair_match=ctx["seed_hair_match"],
    )
    with Image.open(p2_out) as im2:
        p2_crop = np.asarray(im2.convert("RGB").resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS))
    t_p2 = time.perf_counter() - t1

    cm_crop = sp["p2_chroma_mask"][y0:y1, x0:x1]
    if np.any(cm_crop) and np.any(sp["p2_chroma_seed"]):
        seed_lab = cv2.cvtColor(sp["p2_hair_seed_rgb"], cv2.COLOR_RGB2LAB)
        tgt_a = float(np.median(seed_lab[sp["p2_chroma_seed"], 1]))
        tgt_b = float(np.median(seed_lab[sp["p2_chroma_seed"], 2]))
        crop_lab = cv2.cvtColor(p2_crop, cv2.COLOR_RGB2LAB).astype(np.float32)
        l_ch = crop_lab[:, :, 0]
        # Preserve pure black ink (L<=45) and pure studio white (L>=244) while locking hair chroma against glove/tip bleed
        ink_w = np.clip((l_ch - 45.0) / 30.0, 0.0, 1.0) * np.clip((246.0 - l_ch) / 14.0, 0.0, 1.0)
        w_ab = cv2.GaussianBlur(np.where(cm_crop, 0.72, 0.0).astype(np.float32), (7, 7), 0) * ink_w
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


def main():
    args = parse_args()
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
        if getattr(args, "split_passes", False) or getattr(args, "hair_part", "") or getattr(args, "hair_sub", ""):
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
        if getattr(args, "split_passes", False) or getattr(args, "hair_part", "") or getattr(args, "hair_sub", ""):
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
