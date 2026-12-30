"""Union Pose + Depth free-generation motion sprite pipeline for WAI v170 + NOOB-IPA.

Uses `_bald_base/bald-<frame>.png` purely to extract DWPose skeleton + DepthAnythingV2 depth map
and drives `xinsir-controlnet-union-sdxl-1.0.safetensors` from an empty latent (zero stale hair masks,
zero forehead fringe glitches, free lush hairstyles, exact pose & left/right orientation).
Uses dual NOOB-IPA reference (standing head crop + generated idle-1 anchor) and mild safe prompt weights
(1.0~1.18 max) to prevent WAI CFG burn while locking hairstyle, outfit colors, and per-frame expressions.
"""
import json
import os
import time
import urllib.request
import uuid
import cv2
import numpy as np
from PIL import Image

import generate_motion_frames as gmf

# Per-motion / per-frame expression map (positive, negative)
FRAME_EXPR_MAP: dict[str, tuple[str, str]] = {
    "idle": ("calm confident slight smile, focused eyes, closed mouth", "crying, screaming, closed eyes"),
    "step": ("focused determined expression, focused eyes, closed mouth", "sleepy, crying, closed eyes"),
    "back": ("alert guarded expression, focused eyes, closed mouth", "smiling brightly, sleepy, closed eyes"),
    "sway": ("focused eyes, dodging expression, parted lips", "sleepy, crying, closed eyes"),
    "ducking": ("focused expression, lowered brow, closed mouth", "smiling brightly, sleepy, closed eyes"),
    "guard_low": ("determined guarded expression, slight frown, closed mouth", "smiling brightly, sleepy, closed eyes"),
    "guard_high": ("focused defensive expression, slight frown, closed mouth", "smiling brightly, sleepy, closed eyes"),
    "jab": ("determined expression, focused eyes, slightly parted lips", "sleepy, closed eyes, smiling softly, screaming, wide open mouth"),
    "straight": ("determined sharp expression, focused brows, slightly open mouth", "sleepy, closed eyes, smiling softly, screaming, wide open mouth"),
    "hook": ("determined expression, focused brows, slightly open mouth", "sleepy, closed eyes, smiling softly, screaming, wide open mouth"),
    "body": ("focused lunging expression, slight frown, closed mouth", "sleepy, closed eyes, smiling softly, screaming"),
    "right_upper": ("determined expression, focused brows, slightly open mouth", "sleepy, closed eyes, smiling softly, screaming, wide open mouth"),
    "hit_small": ("wincing pained expression, squinted eyes, furrowed brows, slightly parted lips", "smiling, happy, calm, neutral expression, screaming, teeth"),
    "hit_hook_small": ("wincing pained expression, tightly closed eyes, furrowed brows, slightly open mouth", "smiling, happy, calm, neutral expression, screaming, wide open mouth, teeth"),
    "hit_bit": ("pained recoil expression, furrowed brows, tense closed mouth, sharp wince", "smiling, happy, calm, neutral expression, screaming, teeth"),
    "hit_hook_big": ("heavy impact pained expression, tightly closed eyes, furrowed brows, slightly open mouth", "smiling, happy, calm, neutral expression, screaming, wide open mouth, teeth"),
    "hit_body": ("winded pained expression, hunched, furrowed brows, tight closed mouth", "smiling, happy, calm, neutral expression, screaming, teeth"),
    "goesdown": ("exhausted pained expression, closed eyes, parted lips, sweat", "smiling, happy, fierce, screaming"),
    "backfall": ("closed eyes, pained expression, parted lips", "open eyes, smiling, happy, screaming"),
    "canvas_rise": ("tired weary expression, half-closed eyes, parted lips, sweat", "big smile, cheerful, closed eyes"),
    "getup": ("determined tired expression, focused eyes, parted lips", "big smile, cheerful"),
    "lose": ("defeated sad downcast expression, closed eyes, head bowed, slight frown", "smiling, happy, fierce, shouting"),
    "win": ("gentle cheerful smile, warm eyes, happy expression", "sad, angry, exhausted, frowning, closed eyes"),
    "down_appeal": ("confident slight smirk, focused eyes, calm smile", "sad, crying, exhausted, pained"),
}

# Complete pixel-verified per-frame pose descriptions for all 69 `_bald_base` / `_openpose_base` frames.
# Eliminates motion-group generalization so transition frames (guard / wind-up / follow-through / floor) always match OpenPose.
FRAME_POSE_DESCS: dict[str, str] = {
    "back-1": "facing right, side view, stepping backward wide stance, high guard",
    "back-2": "facing right, side view, stepping back knees together, high guard",
    "back-3": "facing right, side view, upright fighting guard stance",
    "backfall-2": "falling backward knocked down mid air, head on left, legs on right",
    "backfall-3": "falling hitting canvas on back, head on left, feet on right",
    "backfall-4": "lying flat knocked down on back, on back, lying, horizontal, head on left, feet on right",
    "body-1": "facing right, side view, upright fighting guard stance",
    "body-2": "facing right, side view, winding up right arm back for body blow",
    "body-3": "facing right, side view, lunging forward low body punch",
    "canvas_rise-2": "sitting propped up on one hand on canvas, head on left, legs on right",
    "canvas_rise-3": "sitting up on canvas recovering, sitting, head on left, legs on right",
    "canvas_rise-4": "rising onto one knee from canvas, one glove on floor, head on right",
    "down_appeal-1": "front view or slight angle, standing relaxed wide stance, one glove near chest, one arm lowered",
    "down_appeal-2": "front view, standing wide confident stance, one glove near chest, one arm lowered",
    "down_appeal-3": "front view or slight angle, standing wide stance, one glove raised, one arm down",
    "down_appeal-4": "facing right, slight angle, relaxed fighting guard stance",
    "ducking-1": "facing right, side view, crouching forward ducking, high guard",
    "ducking-2": "facing right, side view, deep crouch on one knee dodging, tight high guard",
    "ducking-3": "facing right, side view, low crouching ducking, high guard",
    "ducking-4": "facing right, side view, crouching guard stance rising up",
    "getup-1": "lying face down recovering on canvas, on stomach, lying, head on right, feet on left",
    "getup-2": "rising onto one knee, pushing up with one glove on floor, head on right",
    "getup-3": "getting up on one knee, hunched forward, arms hanging down, head on right",
    "getup-4": "facing right, side view, standing back up in fighting guard stance",
    "goesdown-1": "facing right, side view, staggering forward hunched, clutching torso",
    "goesdown-2": "kneeling on both knees leaning forward, one glove on floor, head on right",
    "goesdown-3": "collapsed lying face down on canvas, on stomach, lying, head on right, feet on left",
    "guard_high-1": "facing right, side view, tight high guard, fists protecting face",
    "guard_high-2": "facing right, side view, tight high guard, fists protecting face, leaning slightly back",
    "guard_high-3": "facing right, side view, high guard, fists protecting face",
    "guard_low-1": "facing right, side view, low guard protecting stomach",
    "guard_low-2": "facing right, side view, low guard leaning forward protecting torso",
    "guard_low-3": "facing right, side view, low guard protecting body",
    "hit_bit-1": "facing right, side view, upright fighting guard stance",
    "hit_bit-2": "facing right, side view, head snapped far back recoiling from heavy hit",
    "hit_body-1": "facing right, side view, hunched forward recoiling from body punch, clutching stomach",
    "hit_hook_big-2": "facing right, side view, recoiling back from heavy hook punch, arms dropped slightly",
    "hit_hook_small-2": "facing right, side view, head snapped back recoiling from hook punch",
    "hit_small-1": "facing right, side view, upright fighting guard stance",
    "hit_small-2": "facing right, side view, head tilting back recoiling from light punch",
    "hook-1": "facing right, side view, upright fighting guard stance",
    "hook-2": "facing right, side view, throwing wide extended horizontal punch",
    "hook-3": "facing right, side view, hook punch follow-through across chest",
    "idle-1": "facing right, side view, upright fighting guard stance",
    "idle-2": "facing right, side view, upright fighting guard stance, knees slightly bent",
    "jab-1": "facing right, side view, upright fighting guard stance",
    "jab-2": "facing right, side view, upright fighting guard stance, leaning slightly forward",
    "jab-3": "facing right, side view, throwing straight extended jab punch forward",
    "lose-1": "facing right, side view, upright fighting guard stance, defeated",
    "lose-2": "facing right, side view, standing defeated, one arm lowered, head slight bow",
    "lose-3": "facing right, side view, standing defeated, head bowed, hands low",
    "lose-4": "facing right, side view, hunched forward defeated, head bowed, one arm hanging",
    "right_upper-1": "facing right, side view, upright fighting guard stance",
    "right_upper-2": "facing right, side view, dipping low winding up uppercut, rear arm cocked",
    "right_upper-3": "facing right, side view, throwing rising uppercut punch upward",
    "step-1": "facing right, side view, stepping forward wide stance, high guard",
    "step-2": "facing right, side view, mid-step forward fighting guard stance",
    "step-3": "facing right, side view, upright fighting guard stance",
    "step-4": "facing right, side view, stepping forward fighting guard stance",
    "straight-1": "facing right, side view, upright fighting guard stance",
    "straight-2": "facing right, side view, winding up rear arm back for straight punch",
    "straight-3": "facing right, side view, throwing full extended straight punch forward",
    "sway-1": "facing right, side view, leaning back dodging punch, high guard",
    "sway-2": "facing right, side view, leaning far back dodging punch, hands up",
    "sway-3": "facing right, side view, upright fighting guard stance recovering from sway",
    "win-1": "facing right, slight angle, upright fighting guard stance, smiling",
    "win-2": "facing right, slight angle, relaxed wide victory stance, slight smile",
    "win-3": "facing right, slight angle, relaxed fighting guard stance, smiling",
    "win-4": "front view or slight angle, happy victory pose, one arm raised diagonally outward",
}

# Per-frame expression overrides for transition/guard frames where the motion's climax expression would look wrong.
FRAME_EXPR_OVERRIDE: dict[str, tuple[str, str]] = {
    "body-1": ("focused determined expression, focused eyes, closed mouth", "sleepy, crying, closed eyes"),
    "jab-1": ("focused determined expression, focused eyes, closed mouth", "sleepy, crying, closed eyes"),
    "jab-2": ("focused determined expression, focused eyes, closed mouth", "sleepy, crying, closed eyes"),
    "hook-1": ("focused determined expression, focused eyes, closed mouth", "sleepy, crying, closed eyes"),
    "straight-1": ("focused determined expression, focused eyes, closed mouth", "sleepy, crying, closed eyes"),
    "right_upper-1": ("focused determined expression, focused eyes, closed mouth", "sleepy, crying, closed eyes"),
    "hit_small-1": ("alert guarded expression, focused eyes, closed mouth", "smiling brightly, sleepy, closed eyes"),
    "hit_bit-1": ("alert guarded expression, focused eyes, closed mouth", "smiling brightly, sleepy, closed eyes"),
    "sway-3": ("calm focused expression, focused eyes, closed mouth", "sleepy, crying, closed eyes"),
    "getup-4": ("determined resolute expression, focused eyes, parted lips", "big smile, cheerful, closed eyes"),
    "lose-1": ("tired downcast expression, slight frown", "smiling, happy, fierce, shouting"),
    "lose-2": ("sad downcast expression, tired eyes, slight frown", "smiling, happy, fierce, shouting"),
    "lose-3": ("defeated sad downcast expression, closed eyes, head bowed, slight frown", "smiling, happy, fierce, shouting"),
    "lose-4": ("defeated sad downcast expression, closed eyes, head bowed, slight frown", "smiling, happy, fierce, shouting"),
}


def _safe_stage_square(src_path_or_rgb, dst_fn: str, size: int = 768) -> str:
    if isinstance(src_path_or_rgb, str):
        with Image.open(src_path_or_rgb) as im:
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            bg.alpha_composite(rgba)
            rgb = np.asarray(bg.convert("RGB"))
    else:
        rgb = np.asarray(src_path_or_rgb, dtype=np.uint8)
    h, w = rgb.shape[:2]
    side = max(h, w)
    sq = np.full((side, side, 3), 255, dtype=np.uint8)
    y0, x0 = (side - h) // 2, (side - w) // 2
    sq[y0:y0 + h, x0:x0 + w] = rgb
    out_p = os.path.join(gmf.COMFY_INPUT, dst_fn)
    Image.fromarray(sq).resize((size, size), Image.Resampling.LANCZOS).save(out_p)
    return dst_fn


def _stage_head_crop_square(ref_path: str, dst_fn: str, frac: float = 0.56, size: int = 768) -> str:
    with Image.open(ref_path) as im:
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(rgba)
        rgb = bg.convert("RGB")
    w, h = rgb.size
    side = min(w, max(64, int(h * frac)))
    x0 = (w - side) // 2
    crop = rgb.crop((x0, 0, x0 + side, side)).resize((size, size), Image.Resampling.LANCZOS)
    crop.save(os.path.join(gmf.COMFY_INPUT, dst_fn))
    return dst_fn


def _pick_chroma_bg(args) -> str:
    """Pick a flat chroma-key background color absent from the character's declared palette (or respect manual override)."""
    manual = str(getattr(args, "chroma_bg", "") or "auto").strip().lower()
    if manual in ("green", "magenta", "blue", "white"):
        return manual
    txt = " ".join(str(x or "") for x in [
        args.hair_prompt, args.accent_color, args.shorts_color, args.glove_color,
        args.cuff_color, args.boot_color, args.eye_color, getattr(args, "skirt_prompt", ""),
        getattr(args, "extra", ""),
    ]).lower()
    for name, toks in (
        ("green", ("green", "lime", "emerald", "olive", "teal", "mint", "aqua")),
        ("magenta", ("pink", "magenta", "purple", "violet", "lavender", "rose", "fuchsia", "red", "crimson", "maroon", "coral")),
        ("blue", ("blue", "navy", "cyan", "aqua", "teal", "azure", "indigo")),
    ):
        if not any(t in txt for t in toks):
            return name
    return "white"


def _cutout_chromakey_rgba(rgb: np.ndarray, key: str) -> Image.Image:
    """Interior + border chroma-key cutout with edge despill and largest-component filter."""
    rf, gf, bf = rgb[:, :, 0].astype(np.float32), rgb[:, :, 1].astype(np.float32), rgb[:, :, 2].astype(np.float32)
    corners = np.concatenate([
        rgb[:16, :16].reshape(-1, 3), rgb[:16, -16:].reshape(-1, 3),
        rgb[-16:, :16].reshape(-1, 3), rgb[-16:, -16:].reshape(-1, 3),
    ], axis=0)
    bg = np.median(corners, axis=0).astype(np.float32)
    dist = np.linalg.norm(rgb.astype(np.float32) - bg[None, None, :], axis=-1)
    if key == "green":
        bg_excess = float(bg[1] - max(bg[0], bg[2]))
    elif key == "blue":
        bg_excess = float(bg[2] - max(bg[0], bg[1]))
    else:
        bg_excess = float(min(bg[0], bg[2]) - bg[1])
    # If the model ignored the requested chroma key and drew a neutral/white backdrop,
    # never run interior chroma-distance keying (it punches out white gloves and skin highlights).
    # Desaturated olive/sage green backdrops (e.g. [180,194,136]) still qualify via G-B>=30 & G-R>=8.
    min_bg_exc = 15.0 if key in ("green", "blue") else 25.0
    is_olive_green = (key == "green") and (bg_excess >= 8.0) and (float(bg[1] - bg[2]) >= 30.0)
    if (bg_excess < min_bg_exc) and not is_olive_green:
        return _cutout_flat_bg_rgba(rgb, tol=30.0)
    if key == "green":
        excess = gf - np.maximum(rf, bf)
        is_core = (dist < 22.0) | ((dist < 40.0) & (excess > min(28.0, bg_excess - 6.0))) | ((excess > 35.0) & (gf > 95.0))
        # Shaded olive ground shadows only count when connected to the image border.
        soft_thr = max(8.0, min(18.0, bg_excess - 4.0))
        is_soft = is_core | ((excess > soft_thr) & (gf > 65.0))
    elif key == "blue":
        # Tight thresholds avoid eating cool blue-grey shading on white shorts/boots.
        excess = bf - np.maximum(rf, gf)
        is_core = (dist < 18.0) | ((dist < 36.0) & (excess > min(28.0, bg_excess - 6.0))) | ((excess > 42.0) & (bf > 105.0))
        is_soft = is_core
    else:  # magenta
        excess = np.minimum(rf, bf) - gf
        # Keep interior key very tight so anime blush, closed eyelids, and hair shine are never punched out.
        is_core = (dist < 18.0) & (excess > 28.0)
        # Pastel-pink gradient floors only count when border-connected.
        is_soft = (dist < 42.0) | ((excess > 35.0) & (rf > 95.0) & (bf > 95.0)) | ((excess > 16.0) & (rf > 175.0) & (bf > 130.0))
    _, s_lbl = cv2.connectedComponents(is_soft.astype(np.uint8))
    b_ids = set(np.unique(s_lbl[0, :])) | set(np.unique(s_lbl[-1, :])) | set(np.unique(s_lbl[:, 0])) | set(np.unique(s_lbl[:, -1]))
    b_ids.discard(0)
    is_bg = is_core | np.isin(s_lbl, list(b_ids))
    fg = (~is_bg).astype(np.uint8)
    # Keep only the main character body so stray disconnected heads/insets in empty bg space are dropped.
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n_lbl > 1:
        main_id = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = (labels == main_id).astype(np.uint8)
    is_bg = fg == 0
    # Despill BOTH inner foreground rim AND outer bg pixels sampled by GaussianBlur alpha feathering.
    edge_all = cv2.dilate(is_bg.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    out = rgb.copy()
    if key == "green":
        cap = np.maximum(rf, bf)
        # Neutralize green spill on blurred edge pixels (both inside rim and 1-2px outside fg).
        out[:, :, 1] = np.where(edge_all & (gf > cap), np.clip(cap, 0, 255).astype(np.uint8), out[:, :, 1])
        # Suppress olive/green tint along the very close 3px dark-hair rim.
        rim = (cv2.dilate(is_bg.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (~is_bg)
        avg_rb = (rf + bf) * 0.5
        out[:, :, 1] = np.where(rim & (gf > avg_rb), np.clip(avg_rb, 0, 255).astype(np.uint8), out[:, :, 1])
    elif key == "blue":
        cap = np.maximum(rf, gf)
        out[:, :, 2] = np.where(edge_all & (bf > cap), np.clip(cap, 0, 255).astype(np.uint8), out[:, :, 2])
    else:
        cap = gf
        m_sp = edge_all & (rf > cap) & (bf > cap)
        out[:, :, 0] = np.where(m_sp, np.clip(cap, 0, 255).astype(np.uint8), out[:, :, 0])
        out[:, :, 2] = np.where(m_sp, np.clip(cap, 0, 255).astype(np.uint8), out[:, :, 2])
    # Bleed nearest despilled foreground RGB 2px outward into bg so alpha feathering never pulls raw chroma.
    near_bg = is_bg & (cv2.dilate((~is_bg).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    if near_bg.any() and (~is_bg).any():
        _, nn_idx = cv2.distanceTransformWithLabels(is_bg.astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        fg_y, fg_x = np.where(~is_bg)
        # Map 1-based pixel labels to foreground coordinates via a quick lookup table
        lbl_to_yx = np.zeros((int(nn_idx.max()) + 1, 2), dtype=np.int32)
        fg_lbls = nn_idx[fg_y, fg_x]
        lbl_to_yx[fg_lbls, 0] = fg_y
        lbl_to_yx[fg_lbls, 1] = fg_x
        ny, nx = np.where(near_bg)
        src_yx = lbl_to_yx[nn_idx[ny, nx]]
        out[ny, nx] = out[src_yx[:, 0], src_yx[:, 1]]
    alpha = cv2.GaussianBlur((fg * 255).astype(np.uint8), (3, 3), 0)
    return Image.fromarray(np.dstack([out, alpha]), mode="RGBA")


def _cutout_flat_bg_rgba(rgb: np.ndarray, tol: float = 30.0) -> Image.Image:
    """Border-connected flat-background cutout with gentle 1px edge feather."""
    h, w = rgb.shape[:2]
    corners = np.concatenate([
        rgb[:16, :16].reshape(-1, 3), rgb[:16, -16:].reshape(-1, 3),
        rgb[-16:, :16].reshape(-1, 3), rgb[-16:, -16:].reshape(-1, 3),
    ], axis=0)
    bg_col = np.median(corners, axis=0)
    dist = np.linalg.norm(rgb.astype(np.float32) - bg_col[None, None, :], axis=-1)
    bg_cand = (dist < tol).astype(np.uint8)
    _, labels = cv2.connectedComponents(bg_cand)
    border_ids = (
        set(np.unique(labels[0, :])) | set(np.unique(labels[-1, :]))
        | set(np.unique(labels[:, 0])) | set(np.unique(labels[:, -1]))
    )
    border_ids.discard(0)
    is_bg = np.isin(labels, list(border_ids))
    # Remove any small interior corner gaps of exact same background color inside closed hair/limb loops
    alpha = np.where(is_bg, 0, 255).astype(np.uint8)
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0)
    rgba = np.dstack([rgb, alpha])
    return Image.fromarray(rgba, mode="RGBA")


def _build_dark_preview(rgba_im: Image.Image) -> Image.Image:
    bg = Image.new("RGBA", rgba_im.size, (32, 36, 46, 255))
    bg.alpha_composite(rgba_im)
    return bg.convert("RGB")


def _submit_and_wait(wf: dict, output_key: str = "16", is_cancelled=None) -> str | None:
    payload = json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode("utf-8")
    req = urllib.request.Request(
        f"{gmf.COMFY_URL}/prompt", data=payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        pid = json.loads(resp.read().decode("utf-8"))["prompt_id"]
    for _ in range(240):
        if is_cancelled and is_cancelled():
            return None
        time.sleep(1.5)
        with urllib.request.urlopen(f"{gmf.COMFY_URL}/history/{pid}", timeout=15) as hr:
            hist = json.loads(hr.read().decode("utf-8"))
        if pid in hist:
            outs = hist[pid].get("outputs", {}).get(output_key, {}).get("images", [])
            if outs:
                return os.path.join(gmf.COMFY_OUTPUT, outs[0].get("subfolder", ""), outs[0]["filename"])
            raise RuntimeError(f"ComfyUI Union 오류 ({pid}): {hist[pid].get('status')}")
    raise TimeoutError(f"ComfyUI Union 시간 초과 ({pid})")


# Use pre-verified assets/the-seed/_openpose_base and _depth_base (69/69 each) uniformly on every frame.
OPENPOSE_BASE_DIR = os.path.join(gmf.SEED_ROOT, "_openpose_base")
DEPTH_BASE_DIR = os.path.join(gmf.SEED_ROOT, "_depth_base")
OPENPOSE_VARIANTS_DIR = os.path.join(OPENPOSE_BASE_DIR, "_variants")
DEPTH_VARIANTS_DIR = os.path.join(DEPTH_BASE_DIR, "_variants")
VARIANT_POSE_DESCS = {
    "win": {
        "arms_up": "front view, happy victory pose, both arms raised high in V shape",
        "fist_up": "front view or slight angle, happy victory pose, one arm raised high",
        "side_cheer": "facing right, slight angle, happy victory pose, arm raised cheering",
        "calm_stand": "front view or slight angle, calm proud victory stance",
        "guard_proud": "front view or slight angle, confident victory guard stance",
        "hands_on_hips": "front view, confident victory pose, hands on hips",
        "polite_bow": "slight angle, bowing politely, humble victory pose",
        "high_single_arm": "front view, happy victory pose, one arm raised straight up",
        "chest_fist": "slight angle, proud victory pose, fist near chest",
    },
    "lose": {
        "kneel_floor": "facing right, kneeling defeat pose, both gloves resting on floor, head bowed",
        "arms_hang": "facing right, defeated standing pose, arms hanging limp, head bowed",
        "deep_bow": "facing right, deep defeated bow, head down, arms hanging",
        "upright_downcast": "facing right, standing defeated, head downcast, disappointed",
        "one_knee": "facing right, kneeling on one knee defeated, head down",
        "hands_near_knees": "facing right, exhausted hunched defeat, hands near knees",
    },
}


def load_pose_variants() -> dict[str, list[dict]]:
    """Return available win/lose pose guide variants from _openpose_base/_variants/manifest.json."""
    man_p = os.path.join(OPENPOSE_VARIANTS_DIR, "manifest.json")
    fallback = {
        "win": [{"key": "default", "label": "대각선 뻗기 (기본)", "source": "builtin", "ref": ""}],
        "lose": [{"key": "default", "label": "한손 가슴 숙임 (기본)", "source": "builtin", "ref": ""}],
    }
    if not os.path.isfile(man_p):
        return fallback
    try:
        with open(man_p, "r", encoding="utf-8") as f:
            data = json.load(f)
        out = {}
        for mot in ("win", "lose"):
            items = data.get(mot) if isinstance(data.get(mot), list) else []
            valid = [it for it in items if isinstance(it, dict) and it.get("key") and (
                it["key"] == "default" or os.path.isfile(os.path.join(OPENPOSE_VARIANTS_DIR, mot, it["key"], f"pose-{mot}-4.png"))
            )]
            out[mot] = valid or fallback[mot]
        return out
    except Exception:
        return fallback


def _resolve_variant_choice(mot: str, choice: str, seed: int) -> str:
    """Resolve 'default', explicit key, or deterministic 'random' variant key for a motion job."""
    key = str(choice or "default").strip()
    if key == "default" or not key:
        return "default"
    variants = load_pose_variants().get(mot, [])
    keys = [v["key"] for v in variants if v.get("key")]
    if key == "random":
        if not keys:
            return "default"
        import random as _rnd
        offset = 101 if mot == "win" else 202
        return _rnd.Random(int(seed) + offset).choice(keys)
    return key if key in keys else "default"


# Explicit frame-level closed-eye list (no blind motion-level override on standing transition frames).
CLOSED_EYE_FRAMES = {
    "hit_body-1", "hit_hook_big-2", "hit_hook_small-2",
    "backfall-2", "backfall-3", "backfall-4",
    "goesdown-2", "goesdown-3",
    "getup-1",
    "lose-3", "lose-4",
}


def _compose_mild_outfit(args, include_eyes: bool = True) -> tuple[str, str, str, str]:
    """Return (body_front, core_outfit, extra_other, neg_parts) ordered for WAI/SDXL Chunk-1 attention.

    Respects user-supplied tag weights verbatim without injecting automatic weights on outfit/gear parts.
    """
    import generate_illust_frames as _gi
    pos_parts = []
    neg_parts = []
    free_outfit = bool(getattr(args, "free_outfit", False))
    top_p = str(getattr(args, "top_prompt", "") or "").strip()
    bot_p = str(getattr(args, "bottom_prompt", "") or "").strip()
    glv_p = str(getattr(args, "gloves_prompt", "") or "").strip()
    bot_boots_p = str(getattr(args, "boots_prompt", "") or "").strip()

    acc = (args.accent_color or "").strip().lower()
    if top_p:
        pos_parts.append(top_p)
    elif args.topless:
        pos_parts.append("topless")
    elif acc and not free_outfit:
        pos_parts.append(f"{acc} sports bra")

    if bot_p:
        pos_parts.append(bot_p)
        if args.skirt:
            neg_parts.append("boxing shorts")
    elif args.skirt:
        sp = (args.skirt_prompt or f"{args.shorts_color or args.accent_color or 'white'} pleated skirt").strip()
        pos_parts.append(sp)
        neg_parts.append("boxing shorts")
    elif not free_outfit:
        sc = (args.shorts_color or "").strip().lower()
        if sc:
            pos_parts.append(f"{sc} boxing shorts")

    if glv_p:
        pos_parts.append(glv_p)
    else:
        gc = (args.glove_color or "").strip().lower()
        if gc:
            pos_parts.append(f"{gc} boxing gloves")
        if args.cuff_color:
            pos_parts.append(f"{args.cuff_color} cuffs")

    if bot_boots_p:
        pos_parts.append(bot_boots_p)
    else:
        bc = (args.boot_color or "").strip().lower()
        if bc:
            pos_parts.append(f"{bc} boxing boots")

    if free_outfit:
        if not args.topless and "sports bra" not in top_p.lower():
            neg_parts.append("sports bra")
        if not args.skirt and "boxing shorts" not in bot_p.lower():
            neg_parts.append("boxing shorts")

    body_key = str(getattr(args, "body_type", "standard") or "standard").strip().lower()
    body_tag = {"slim": "slim", "slender": "slender, thin"}.get(body_key, "")
    explicit_body = str(getattr(args, "body_tags", "") or "").strip()
    extra_body, extra_other = _gi.split_body_tags(args.extra or "")
    body_front = ", ".join(s for s in (body_tag, explicit_body, extra_body) if s and s.strip())
    if include_eyes and args.eye_color:
        pos_parts.append(f"{args.eye_color} eyes")
    rule_pos, rule_neg = _gi.apply_preset_rules({
        "hair": args.hair_prompt or "",
        "eyes": f"{args.eye_color} eyes" if args.eye_color else "",
        "gloves": glv_p or (f"{args.glove_color} boxing gloves" if args.glove_color else ""),
        "top": top_p or ("topless" if args.topless else ""),
        "bottom": bot_p or (args.skirt_prompt if args.skirt else ""),
        "boots": bot_boots_p or (f"{args.boot_color} boxing boots" if args.boot_color else ""),
        "body_tags": str(getattr(args, "body_tags", "") or ""),
        "extra": str(getattr(args, "extra", "") or ""),
    })
    if rule_pos:
        pos_parts.append(rule_pos)
    if rule_neg:
        neg_parts.append(rule_neg)
    return body_front, ", ".join(pos_parts), extra_other, ", ".join(neg_parts)


def _match_rgba_lab_kmeans(src_rgba: np.ndarray, ref_centers: np.ndarray, ref_sub: np.ndarray, ref_lbls: np.ndarray, n_clusters: int = 5, strength: float = 0.85) -> np.ndarray:
    """Transfer reference LAB color-cluster chroma statistics to src while keeping alpha, ink, and white highlights."""
    sa = src_rgba[:, :, 3] > 200
    s_lab = cv2.cvtColor(cv2.cvtColor(src_rgba[:, :, :3], cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2LAB).astype(np.float32)
    fg_mask_flat = (sa & (s_lab[:, :, 0] >= 18)).reshape(-1)
    if int(np.sum(fg_mask_flat)) < 500:
        return src_rgba.copy()
    flat_s = s_lab.reshape(-1, 3)
    sp = flat_s[fg_mask_flat]
    w = np.array([0.85, 1.15, 1.15], dtype=np.float32)
    dists = np.linalg.norm((sp[:, None, :] - ref_centers[None, :, :]) * w[None, None, :], axis=-1)
    nearest = np.argmin(dists, axis=-1)
    min_d = np.min(dists, axis=-1)

    out_lab = s_lab.copy()
    fg_idx = np.where(fg_mask_flat)[0]
    is_white = (s_lab[:, :, 0] > 230) & (np.abs(s_lab[:, :, 1] - 128) < 8) & (np.abs(s_lab[:, :, 2] - 128) < 8)
    for k in range(n_clusters):
        sel_r = (ref_lbls.ravel() == k)
        sel_s = (nearest == k) & (min_d < 36.0)
        if int(np.sum(sel_r)) < 120 or int(np.sum(sel_s)) < 120:
            continue
        rm_a, rs_a = float(np.mean(ref_sub[sel_r, 1])), max(1.0, float(np.std(ref_sub[sel_r, 1])))
        rm_b, rs_b = float(np.mean(ref_sub[sel_r, 2])), max(1.0, float(np.std(ref_sub[sel_r, 2])))
        sm_a, ss_a = float(np.mean(sp[sel_s, 1])), max(1.0, float(np.std(sp[sel_s, 1])))
        sm_b, ss_b = float(np.mean(sp[sel_s, 2])), max(1.0, float(np.std(sp[sel_s, 2])))
        m_full = np.zeros(flat_s.shape[0], dtype=np.float32)
        m_full[fg_idx[sel_s]] = 1.0
        wf = cv2.GaussianBlur(m_full.reshape(s_lab.shape[:2]), (5, 5), 0)
        wf[is_white] = 0.0
        va = (s_lab[:, :, 1] - sm_a) * min(1.0, rs_a / ss_a) + rm_a
        vb = (s_lab[:, :, 2] - sm_b) * min(1.0, rs_b / ss_b) + rm_b
        out_lab[:, :, 1] = out_lab[:, :, 1] * (1.0 - strength * wf) + np.clip(va, 0, 255) * (strength * wf)
        out_lab[:, :, 2] = out_lab[:, :, 2] * (1.0 - strength * wf) + np.clip(vb, 0, 255) * (strength * wf)

    res = src_rgba.copy()
    res[:, :, :3] = cv2.cvtColor(cv2.cvtColor(np.clip(out_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2RGB)
    return res


def match_motions_color_to_ref(
    out_dir: str,
    prev_dir: str,
    ref_frame: str = "idle-1",
    n_clusters: int = 5,
    strength: float = 0.85,
    log=None,
) -> int:
    """Normalize motion frames' LAB color clusters to ref_frame with one-time backup under _color_match_backup."""
    ref_p = gmf.motion_frame_path(out_dir, ref_frame)
    assert os.path.isfile(ref_p), f"기준 프레임({ref_frame}.png)이 없습니다."
    bk_root = os.path.join(out_dir, "_color_match_backup")
    os.makedirs(prev_dir, exist_ok=True)
    # Read ref from backup if available so repeated runs always match the original reference palette.
    ref_bk = os.path.join(bk_root, ref_frame.split("-", 1)[0], f"{ref_frame}.png")
    ref_src = ref_bk if os.path.isfile(ref_bk) else ref_p
    with Image.open(ref_src) as im_r:
        ref_rgba = np.asarray(im_r.convert("RGBA"))
    ra = ref_rgba[:, :, 3] > 200
    r_lab = cv2.cvtColor(cv2.cvtColor(ref_rgba[:, :, :3], cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2LAB).astype(np.float32)
    r_fg = r_lab[ra & (r_lab[:, :, 0] >= 18)]
    assert len(r_fg) >= 500, f"기준 프레임({ref_frame}) 전경 픽셀이 부족합니다."
    cv2.setRNGSeed(42)
    rng = np.random.default_rng(42)
    r_sub = r_fg[rng.choice(len(r_fg), min(8000, len(r_fg)), replace=False)]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 1.0)
    _, r_lbls, r_centers = cv2.kmeans(r_sub, n_clusters, None, criteria, 3, cv2.KMEANS_PP_CENTERS)

    import shutil
    cnt = 0
    for root, dirs, files in os.walk(out_dir):
        dirs[:] = [d for d in dirs if not d.startswith("_")]
        for fn in sorted(files):
            if not fn.lower().endswith(".png") or "-" not in fn[:-4]:
                continue
            fr = fn[:-4]
            if fr == ref_frame:
                continue
            fp = os.path.join(root, fn)
            rel = os.path.relpath(fp, out_dir)
            bk_p = os.path.join(bk_root, rel)
            if not os.path.isfile(bk_p):
                os.makedirs(os.path.dirname(bk_p), exist_ok=True)
                shutil.copy2(fp, bk_p)
            with Image.open(bk_p) as im_s:
                src_rgba = np.asarray(im_s.convert("RGBA"))
            fixed = _match_rgba_lab_kmeans(src_rgba, r_centers, r_sub, r_lbls, n_clusters=n_clusters, strength=strength)
            fixed_im = Image.fromarray(fixed, mode="RGBA")
            fixed_im.save(fp, "PNG")
            _build_dark_preview(fixed_im).save(os.path.join(prev_dir, f"{fr}_dark.png"), "PNG")
            cnt += 1
    if log:
        log(f"색맞춤 완료: 기준={ref_frame}, {cnt}장 정규화 (백업: _color_match_backup)")
    return cnt


def revert_motions_color_match(out_dir: str, prev_dir: str, log=None) -> int:
    """Restore original motion PNGs from _color_match_backup and rebuild dark previews."""
    import shutil
    bk_root = os.path.join(out_dir, "_color_match_backup")
    if not os.path.isdir(bk_root):
        return 0
    os.makedirs(prev_dir, exist_ok=True)
    cnt = 0
    for root, _, files in os.walk(bk_root):
        for fn in sorted(files):
            if not fn.lower().endswith(".png"):
                continue
            bk_p = os.path.join(root, fn)
            rel = os.path.relpath(bk_p, bk_root)
            dst_p = os.path.join(out_dir, rel)
            os.makedirs(os.path.dirname(dst_p), exist_ok=True)
            shutil.copy2(bk_p, dst_p)
            with Image.open(dst_p) as im_r:
                _build_dark_preview(im_r.convert("RGBA")).save(os.path.join(prev_dir, f"{fn[:-4]}_dark.png"), "PNG")
            cnt += 1
    shutil.rmtree(bk_root, ignore_errors=True)
    if log:
        log(f"색맞춤 원복 완료: {cnt}장 복구")
    return cnt


def run_union_motion_job(
    args,
    frames: list[str],
    out_dir: str,
    prev_dir: str,
    ckpt_name: str = "waiIllustriousSDXL_v170.safetensors",
    lora_name: str = r"bloomblow\bloomblow_motion_wai17_v1.safetensors",
    ip_file: str = "ip_adapter_Noobtest_800000.bin",
    cfg: float = 5.5,
    skip_existing: bool = False,
    log=None,
    set_total=None,
    set_progress=None,
    set_current=None,
    set_last_output=None,
    is_cancelled=None,
) -> int:
    """Run Union ControlNet (DWPose + DepthAnythingV2) free-generation motion frames."""
    bald_dir = os.path.join(gmf.SEED_ROOT, "_bald_base")
    assert os.path.isfile(os.path.join(bald_dir, "bald-idle-1.png")), "_bald_base 소체가 필요합니다."
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(prev_dir, exist_ok=True)

    # Use full-body standing ref uniformly across all frames so NOOB-IPA sees full outfit colors.
    full_ref_fn = ""
    if args.ref_image and os.path.isfile(args.ref_image):
        full_ref_fn = _safe_stage_square(args.ref_image, "bbunion_stand_full_ref.png", 768)
    # Auxiliary idle-1 anchor (cutout on white bg) used only on upright frames to prevent floor-hair pull.
    floor_motions = {"backfall", "goesdown", "canvas_rise", "getup"}
    idle_anchor_fn = ""
    idle_existing = gmf.motion_frame_path(out_dir, "idle-1")
    if skip_existing and os.path.isfile(idle_existing):
        idle_anchor_fn = _safe_stage_square(idle_existing, "bbunion_idle_anchor.png", 768)
    toonout_p = gmf.find_rembg_model(gmf.COMFY_ROOT, "birefnet-toonout.onnx") or ""

    hair_pos = (args.hair_prompt or "").strip()
    bg_key = _pick_chroma_bg(args)
    bg_pos = f"({bg_key} background:1.35), no background"
    _bleed_negs = {
        "green": "green outline, green tint",
        "magenta": "magenta outline, pink tint",
        "blue": "blue outline, blue tint",
    }.get(bg_key, "")
    bg_neg = (
        "black background, drop shadow, gradient background"
        if bg_key == "white"
        else ", ".join(filter(None, [
            "white background, black background, drop shadow, gradient background",
            _bleed_negs,
        ]))
    )
    picked_variants = {
        "win": _resolve_variant_choice("win", getattr(args, "win_pose", "default"), int(args.seed)),
        "lose": _resolve_variant_choice("lose", getattr(args, "lose_pose", "default"), int(args.seed)),
    }
    variant_meta_map = {
        mot: {v["key"]: v for v in load_pose_variants().get(mot, []) if v.get("key")}
        for mot in ("win", "lose")
    }
    if log and (picked_variants["win"] != "default" or picked_variants["lose"] != "default"):
        log(f"포즈 변형 선택: win={picked_variants['win']}, lose={picked_variants['lose']}")

    if set_total:
        set_total(len(frames))
    if set_progress:
        set_progress(0)

    done = 0
    for idx, fr in enumerate(frames, 1):
        if is_cancelled and is_cancelled():
            if log:
                log(f"중지됨 ({done}/{len(frames)})")
            break
        if set_current:
            set_current(fr)
        out_png = gmf.motion_frame_path(out_dir, fr, create_dir=True)
        existing_png = gmf.motion_frame_path(out_dir, fr)
        prev_png = os.path.join(prev_dir, f"{fr}_dark.png")
        if skip_existing and os.path.isfile(existing_png):
            if set_progress:
                set_progress(idx)
            if log:
                log(f"[{idx}/{len(frames)}] 스킵: {fr}")
            done += 1
            continue

        bald_p = os.path.join(bald_dir, f"bald-{fr}.png")
        if not os.path.isfile(bald_p):
            if log:
                log(f"[{idx}/{len(frames)}] _bald_base 없음 스킵: {fr}")
            continue
        bald_fn = f"bbunion_bald_{fr}.png"
        _safe_stage_square(bald_p, bald_fn, 1024)

        mot = fr.split("-", 1)[0]
        ord_num = int(fr.rsplit("-", 1)[1]) if "-" in fr and fr.rsplit("-", 1)[1].isdigit() else 4
        var_key = picked_variants.get(mot, "default")
        is_closed = fr in CLOSED_EYE_FRAMES
        default_desc = FRAME_POSE_DESCS.get(fr, f"facing right, side view, {fr}")
        # Per-frame pose descriptions from manifest.json so every frame (1-4) matches its own OpenPose skeleton.
        frame_descs = variant_meta_map.get(mot, {}).get(var_key, {}).get("frames") if var_key != "default" else None
        if isinstance(frame_descs, dict) and str(ord_num) in frame_descs:
            pose_desc = frame_descs[str(ord_num)]
        else:
            pose_desc = default_desc
        expr_pos, expr_neg = FRAME_EXPR_OVERRIDE.get(fr) or FRAME_EXPR_MAP.get(mot, ("focused expression", "crying"))
        body_front, outfit_pos, extra_other, outfit_neg = _compose_mild_outfit(args, include_eyes=not is_closed)
        eye_pos = "(closed eyes:1.25), " if is_closed else ""
        eye_neg = f"(open eyes:1.25), {args.eye_color} eyes, looking at viewer" if (is_closed and args.eye_color) else ("(open eyes:1.25), looking at viewer" if is_closed else ("" if mot == "win" else "looking at viewer"))
        nsfw_tok = "nsfw" if args.topless else ""
        role_tok = "" if getattr(args, "free_outfit", False) else "female boxer"
        import generate_illust_frames as _gi_dedupe
        # WAI/SDXL Chunk-1 order: trigger -> subject -> body -> pose/expr -> nsfw/outfit -> hair -> props -> style/bg.
        pos = _gi_dedupe.dedupe_prompt_tags(
            "bloomblow_motion, 1girl, solo",
            role_tok,
            body_front,
            pose_desc,
            expr_pos,
            eye_pos.strip(", "),
            nsfw_tok,
            outfit_pos,
            hair_pos,
            extra_other,
            "cel shading, defined shading, rich shading, simple background, solid background",
            bg_pos,
        )
        base_neg_raw = getattr(args, "motion_base_negative", None)
        # WAI priority order: frame-specific & user part negatives first (Chunk 1), generic quality/boilerplate last.
        expr_anti_gag = "exaggerated expression, comic face, distorted face, wide open mouth, screaming"
        if base_neg_raw is not None:
            neg = _gi_dedupe.dedupe_prompt_tags(
                eye_neg,
                expr_neg,
                getattr(args, "negative", ""),
                outfit_neg,
                bg_neg,
                expr_anti_gag,
                base_neg_raw,
            )
        else:
            neg = _gi_dedupe.dedupe_prompt_tags(
                eye_neg,
                expr_neg,
                getattr(args, "negative", ""),
                outfit_neg,
                bg_neg,
                expr_anti_gag,
                "glow, aura, dramatic lighting",
                "bad quality, worst quality, sketch, censor, bald, bad anatomy, extra arms, extra legs, multiple girls, text, watermark, floating clothes",
            )

        # Use ease out (prompt-friendly identity lock) so dual refs hold body/hair/face without blocking OpenPose.
        wt_type = "ease out"
        ip_w = float(args.ip_weight if args.ip_weight is not None else 0.55)
        ip_end = 0.80
        use_lora = float(args.lora_strength if args.lora_strength is not None else 0.40)
        pose_override_p = (
            os.path.join(OPENPOSE_VARIANTS_DIR, mot, var_key, f"pose-{fr}.png")
            if var_key != "default" else os.path.join(OPENPOSE_BASE_DIR, f"pose-{fr}.png")
        )
        if not os.path.isfile(pose_override_p):
            pose_override_p = os.path.join(OPENPOSE_BASE_DIR, f"pose-{fr}.png")
        use_pre_pose = os.path.isfile(pose_override_p)
        if use_pre_pose:
            pose_fn = f"bbunion_pose_{fr}.png"
            _safe_stage_square(pose_override_p, pose_fn, 1024)
        depth_override_p = (
            os.path.join(DEPTH_VARIANTS_DIR, mot, var_key, f"depth-{fr}.png")
            if var_key != "default" else os.path.join(DEPTH_BASE_DIR, f"depth-{fr}.png")
        )
        if not os.path.isfile(depth_override_p):
            depth_override_p = os.path.join(DEPTH_BASE_DIR, f"depth-{fr}.png")
        use_pre_depth = os.path.isfile(depth_override_p)
        if use_pre_depth:
            depth_fn = f"bbunion_depth_{fr}.png"
            _safe_stage_square(depth_override_p, depth_fn, 1024)
        use_depth = True
        wf = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt_name}},
            # Keep LoRA style on UNet only, matching illust (strength_clip=0.0 avoids CLIP color bleed).
            "2": {"class_type": "LoraLoader", "inputs": {
                "model": ["1", 0], "clip": ["1", 1], "lora_name": lora_name,
                "strength_model": use_lora, "strength_clip": 0.0,
            }},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 1], "text": pos}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 1], "text": neg}},
            "12": {"class_type": "ControlNetLoader", "inputs": {"control_net_name": "xinsir-controlnet-union-sdxl-1.0.safetensors"}},
            "40": {"class_type": "SetUnionControlNetType", "inputs": {"control_net": ["12", 0], "type": "openpose"}},
            "13a": {"class_type": "ControlNetApplyAdvanced", "inputs": {
                "positive": ["3", 0], "negative": ["4", 0], "control_net": ["40", 0],
                "image": ["31", 0], "strength": 0.85, "start_percent": 0.0, "end_percent": 0.85,
            }},
            "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
            "15": {"class_type": "VAEDecode", "inputs": {"samples": ["14", 0], "vae": ["1", 2]}},
            "16": {"class_type": "SaveImage", "inputs": {"images": ["15", 0], "filename_prefix": f"BloomBlowUnion/{fr}"}},
        }
        if use_pre_pose:
            wf["31"] = {"class_type": "LoadImage", "inputs": {"image": pose_fn}}
        else:
            wf["30"] = {"class_type": "LoadImage", "inputs": {"image": bald_fn}}
            wf["31"] = {"class_type": "DWPreprocessor", "inputs": {
                "image": ["30", 0], "detect_hand": "enable", "detect_body": "enable", "detect_face": "enable",
                "resolution": 1024, "scale_stick_for_xinsr_cn": "enable",
            }}
        cond_pos, cond_neg = ["13a", 0], ["13a", 1]
        if use_depth:
            if use_pre_depth:
                wf["33"] = {"class_type": "LoadImage", "inputs": {"image": depth_fn}}
                dep_img = ["33", 0]
            else:
                wf.setdefault("30", {"class_type": "LoadImage", "inputs": {"image": bald_fn}})
                wf["33"] = {"class_type": "DepthAnythingV2Preprocessor", "inputs": {"image": ["30", 0], "resolution": 1024}}
                dep_img = ["33", 0]
            wf["41"] = {"class_type": "SetUnionControlNetType", "inputs": {"control_net": ["12", 0], "type": "depth"}}
            wf["13b"] = {"class_type": "ControlNetApplyAdvanced", "inputs": {
                "positive": ["13a", 0], "negative": ["13a", 1], "control_net": ["41", 0],
                "image": dep_img, "strength": 0.35, "start_percent": 0.0, "end_percent": 0.30,
            }}
            cond_pos, cond_neg = ["13b", 0], ["13b", 1]
        model_out = ["2", 0]
        # Use IPAdapterTiled with idle-1 single anchor on upright frames (no dual-ref token bloat)
        # and fighting_pose single ref on idle-1 itself and floor frames (no upright-hair pull).
        use_idle_anchor = bool(idle_anchor_fn and fr != "idle-1" and mot not in floor_motions)
        if (full_ref_fn or use_idle_anchor) and ip_w > 0:
            wf["20"] = {"class_type": "IPAdapterModelLoader", "inputs": {"ipadapter_file": ip_file}}
            wf["21"] = {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"}}
            if use_idle_anchor:
                wf["24"] = {"class_type": "LoadImage", "inputs": {"image": idle_anchor_fn}}
                ip_img = ["24", 0]
            else:
                wf["22"] = {"class_type": "LoadImage", "inputs": {"image": full_ref_fn}}
                ip_img = ["22", 0]
            wf["23"] = {"class_type": "IPAdapterTiled", "inputs": {
                "model": ["2", 0], "ipadapter": ["20", 0], "image": ip_img, "clip_vision": ["21", 0],
                "weight": ip_w, "weight_type": wt_type, "combine_embeds": "concat",
                "start_at": 0.0, "end_at": ip_end, "sharpening": 0.0, "embeds_scaling": "K+V",
            }}
            model_out = ["23", 0]

        # Curb ControlNet/CFG over-conditioning saturation spikes across pastel hair without muting high-sat colors.
        wf["26"] = {"class_type": "RescaleCFG", "inputs": {"model": model_out, "multiplier": 0.70}}
        wf["14"] = {"class_type": "KSampler", "inputs": {
            "model": ["26", 0], "seed": int(args.seed), "steps": 28, "cfg": float(cfg),
            "sampler_name": "euler", "scheduler": "normal",
            "positive": cond_pos, "negative": cond_neg,
            "latent_image": ["5", 0], "denoise": 1.0,
        }}

        if log:
            ref_tag = "idle-tiled" if use_idle_anchor else ("full-tiled" if full_ref_fn else "none")
            cn_tag = "pose+depth" if use_depth else "pose"
            log(f"[{idx}/{len(frames)}] Union ({cn_tag}) 실행 중: {fr} (bg={bg_key}, wt={wt_type}, ip={ref_tag}@{ip_w:.2f}, lora={use_lora:.2f}, seed={args.seed})")
            log(f"  POS: {pos}")
            log(f"  NEG: {neg}")
        t0 = time.perf_counter()
        gen_p = _submit_and_wait(wf, "16", is_cancelled=is_cancelled)
        if gen_p is None:
            if log:
                log(f"중지됨 ({done}/{len(frames)})")
            break
        with Image.open(gen_p) as im_g:
            raw_rgb = np.asarray(im_g.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS))
        if bg_key == "white":
            rgba_im = _cutout_flat_bg_rgba(raw_rgb)
            rgba_im.save(out_png, "PNG")
            if toonout_p:
                try:
                    _bt = str(getattr(args, "body_type", "standard") or "standard").strip().lower()
                    gmf.ai_clean_frame_file(out_png, prev_png, toonout_p, style="", frame="", skirt=bool(args.skirt), topless=bool(args.topless), body_type=_bt)
                except Exception:
                    _build_dark_preview(rgba_im).save(prev_png, "PNG")
            else:
                _build_dark_preview(rgba_im).save(prev_png, "PNG")
        else:
            rgba_im = _cutout_chromakey_rgba(raw_rgb, bg_key)
            rgba_im.save(out_png, "PNG")
            _build_dark_preview(rgba_im).save(prev_png, "PNG")
        if fr == "idle-1" and os.path.isfile(out_png):
            # Stage cutout RGBA (composited onto clean white) so zero chromakey bg leaks into IP-Adapter.
            idle_anchor_fn = _safe_stage_square(out_png, "bbunion_idle_anchor.png", 768)
        done += 1
        if set_progress:
            set_progress(idx)
        if set_last_output:
            set_last_output(out_png)
        if log:
            log(f"[{idx}/{len(frames)}] 완료: {fr} ({time.perf_counter() - t0:.1f}s)")

    return done
