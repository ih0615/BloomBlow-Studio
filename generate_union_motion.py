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
    "step": ("focused determined expression, alert eyes, closed mouth", "sleepy, crying, closed eyes"),
    "back": ("alert guarded expression, focused eyes, closed mouth", "smiling brightly, sleepy, closed eyes"),
    "sway": ("focused sharp eyes, dodging expression, parted lips", "sleepy, crying, closed eyes"),
    "ducking": ("intense focused expression, lowered brow, clenched teeth", "smiling brightly, sleepy, closed eyes"),
    "guard_low": ("determined guarded expression, furrowed brows, closed mouth", "smiling brightly, sleepy, closed eyes"),
    "guard_high": ("focused defensive expression, furrowed brows, tense mouth", "smiling brightly, sleepy, closed eyes"),
    "jab": ("determined fierce expression, furrowed brows, open mouth shouting", "sleepy, closed eyes, smiling softly"),
    "straight": ("fierce intense shouting expression, sharp furrowed brows, open mouth", "sleepy, closed eyes, smiling softly"),
    "hook": ("aggressive shouting expression, furrowed brows, open mouth", "sleepy, closed eyes, smiling softly"),
    "body": ("intense lunging expression, furrowed brows, clenched teeth", "sleepy, closed eyes, smiling softly"),
    "right_upper": ("fierce powerful shouting expression, furrowed brows, open mouth", "sleepy, closed eyes, smiling softly"),
    "hit_small": ("startled wincing expression, squinting eyes, parted lips", "smiling, happy, calm"),
    "hit_hook_small": ("wincing pained expression, squeezed eyes, open mouth, blush", "smiling, happy, calm"),
    "hit_bit": ("pained recoil expression, furrowed brows, clenched teeth", "smiling, happy, calm"),
    "hit_hook_big": ("heavy impact pained expression, closed eyes, open mouth screaming, blush", "smiling, happy, calm"),
    "hit_body": ("winded pained expression, hunched, clenched teeth, grimace", "smiling, happy, calm"),
    "goesdown": ("collapsing pained expression, closed eyes, open mouth, sweat", "smiling, happy, fierce"),
    "backfall": ("closed eyes, squeezed shut eyes, pained expression, slightly open mouth, blush", "open eyes, smiling, happy"),
    "canvas_rise": ("exhausted panting expression, half-closed weary eyes, slightly open mouth, sweat", "big smile, cheerful, closed eyes"),
    "getup": ("determined exhausted expression, furrowed brows, sweat, parted lips", "big smile, cheerful"),
    "lose": ("defeated sad downcast expression, closed eyes, head bowed, slight frown", "smiling, happy, fierce, shouting"),
    "win": ("bright cheerful happy smile, sparkling eyes, joyful expression, open mouth smile", "sad, angry, exhausted, frowning, closed eyes"),
    "down_appeal": ("confident playful smirk, relaxed eyes, poised smile", "sad, crying, exhausted, pained"),
}

FLOOR_ORIENT_DESCS = {
    "backfall-2": "backfall-2, falling backward knocked down mid air, head on left, legs on right",
    "backfall-3": "backfall-3, falling hitting canvas on back, head on left, feet on right",
    "backfall-4": "backfall-4, lying flat knocked down on back, on back, lying, horizontal, head on left, feet on right",
    "canvas_rise-2": "canvas_rise-2, reclining propped on elbow on canvas, head on left, legs on right",
    "canvas_rise-3": "canvas_rise-3, sitting up on canvas recovering, sitting, head on left, legs on right",
    "canvas_rise-4": "canvas_rise-4, rising onto knee from canvas, head on right",
    "goesdown-2": "goesdown-2, falling to knees collapsing down, head on right",
    "goesdown-3": "goesdown-3, collapsed lying face down on canvas, on stomach, lying, head on right, feet on left",
    "getup-1": "getup-1, lying face down recovering on canvas, on stomach, lying, head on right, feet on left",
    "getup-2": "getup-2, pushing up on hands and knees, head on right",
    "getup-3": "getup-3, getting up on one knee, head on right",
    "getup-4": "getup-4, standing back up fighting stance, facing right, side view",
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
        ("magenta", ("pink", "magenta", "purple", "violet", "lavender", "rose", "fuchsia", "red", "crimson", "maroon")),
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
        excess = gf - np.maximum(rf, bf)
        is_core = (dist < 40.0) | ((excess > 35.0) & (gf > 95.0))
        # Shaded olive ground shadows only count when connected to the image border.
        is_soft = is_core | ((excess > 18.0) & (gf > 65.0))
    elif key == "blue":
        # Tight thresholds avoid eating cool blue-grey shading on white shorts/boots.
        excess = bf - np.maximum(rf, gf)
        is_core = (dist < 36.0) | ((excess > 42.0) & (bf > 105.0))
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
    edge = (cv2.dilate(is_bg.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (~is_bg)
    out = rgb.copy()
    if key == "green":
        cap = np.maximum(rf, bf) + 4.0
        out[:, :, 1] = np.where(edge & (gf > cap), np.clip(cap, 0, 255).astype(np.uint8), out[:, :, 1])
    elif key == "blue":
        cap = np.maximum(rf, gf) + 4.0
        out[:, :, 2] = np.where(edge & (bf > cap), np.clip(cap, 0, 255).astype(np.uint8), out[:, :, 2])
    else:
        cap = gf + 4.0
        m_sp = edge & (rf > cap) & (bf > cap)
        out[:, :, 0] = np.where(m_sp, np.clip(cap, 0, 255).astype(np.uint8), out[:, :, 0])
        out[:, :, 2] = np.where(m_sp, np.clip(cap, 0, 255).astype(np.uint8), out[:, :, 2])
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
CLOSED_EYE_MOTIONS = {"hit_body", "hit_hook_big", "hit_hook_small", "backfall", "goesdown", "lose"}
CLOSED_EYE_FRAMES = {"getup-1"}


def _compose_mild_outfit(args, include_eyes: bool = True) -> tuple[str, str]:
    pos_parts = []
    neg_parts = []
    free_outfit = bool(getattr(args, "free_outfit", False))
    acc = (args.accent_color or "").strip().lower()
    if args.topless:
        pos_parts.append("topless, bare chest, nipples")
        neg_parts.append("sports bra, bra, bandeau, bikini top")
    elif acc:
        pos_parts.append(f"({acc} sports bra:1.15)")

    if args.skirt:
        sp = (args.skirt_prompt or f"{args.shorts_color or args.accent_color or 'white'} pleated skirt").strip()
        pos_parts.append(f"({sp}:1.1)")
        neg_parts.append("boxing shorts")
    else:
        sc = (args.shorts_color or "").strip().lower()
        if sc:
            pos_parts.append(f"({sc} boxing shorts:1.1)")

    gc = (args.glove_color or "").strip().lower()
    if gc:
        pos_parts.append(f"({gc} boxing gloves:1.2)")
    if args.cuff_color:
        pos_parts.append(f"{args.cuff_color} cuffs")

    bc = (args.boot_color or "").strip().lower()
    if bc:
        pos_parts.append(f"{bc} boxing boots")

    if free_outfit:
        if not args.topless:
            neg_parts.append("sports bra")
        if not args.skirt:
            neg_parts.append("boxing shorts")

    if include_eyes and args.eye_color:
        pos_parts.append(f"{args.eye_color} eyes")
    if args.extra:
        pos_parts.append(args.extra.strip())
    return ", ".join(pos_parts), ", ".join(neg_parts)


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

    # Use full-body standing ref (not top-56% head crop) uniformly across all frames so NOOB-IPA sees full outfit colors.
    full_ref_fn = ""
    if args.ref_image and os.path.isfile(args.ref_image):
        full_ref_fn = _safe_stage_square(args.ref_image, "bbunion_stand_full_ref.png", 768)
    toonout_p = gmf.find_rembg_model(gmf.COMFY_ROOT, "birefnet-toonout.onnx") or ""

    hair_pos = (args.hair_prompt or "").strip()
    bg_key = _pick_chroma_bg(args)
    bg_pos = f"({bg_key} background:1.35), no background"
    bg_neg = "black background, dark background, grey background, gray background, drop shadow, cast shadow, ground shadow, gradient background" if bg_key == "white" else "white background, black background, dark background, grey background, gray background, drop shadow, cast shadow, ground shadow, gradient background"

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
        is_closed = (mot in CLOSED_EYE_MOTIONS) or (fr in CLOSED_EYE_FRAMES)
        pose_desc = FLOOR_ORIENT_DESCS.get(fr, "front view or slight angle, happy victory pose" if mot == "win" else f"facing right, side view, {fr}")
        expr_pos, expr_neg = FRAME_EXPR_MAP.get(mot, ("focused expression", "crying"))
        outfit_pos, outfit_neg = _compose_mild_outfit(args, include_eyes=not is_closed)
        eye_pos = "(closed eyes:1.25), " if is_closed else ""
        eye_neg = f"(open eyes:1.25), {args.eye_color} eyes, looking at viewer" if (is_closed and args.eye_color) else ("(open eyes:1.25), looking at viewer" if is_closed else ("" if mot == "win" else "looking at viewer"))
        nsfw_tok = "nsfw, " if args.topless else ""
        role_tok = "" if getattr(args, "free_outfit", False) else "female boxer, "
        # Keep mild weights (1.0~1.20 max) to avoid WAI v170 CFG skin burn!
        pos = (
            f"bloomblow_motion, 1girl, solo, {role_tok}{pose_desc}, {nsfw_tok}"
            f"{expr_pos}, {eye_pos}{hair_pos}, {outfit_pos}, "
            "flat color, cel shading, even lighting, simple background, solid background, no shadow, " + bg_pos
        )
        neg = ", ".join(filter(None, [
            "bad quality, worst quality, sketch, censor",
            "glow, aura, halo, dramatic lighting",
            bg_neg,
            outfit_neg, expr_neg, eye_neg,
            "bald, shaved head, bad anatomy, extra arms, extra legs, multiple girls, text, watermark, floating clothes",
        ]))

        # Uniform style transfer from standing ref across all frames (no floor/upright split, no floating upright hair).
        wt_type = "style transfer"
        ip_w = float(args.ip_weight if args.ip_weight is not None else 0.55)
        ip_end = 0.80
        use_lora = float(args.lora_strength if args.lora_strength is not None else 0.40)
        pose_override_p = os.path.join(OPENPOSE_BASE_DIR, f"pose-{fr}.png")
        use_pre_pose = os.path.isfile(pose_override_p)
        if use_pre_pose:
            pose_fn = f"bbunion_pose_{fr}.png"
            _safe_stage_square(pose_override_p, pose_fn, 1024)
        depth_override_p = os.path.join(DEPTH_BASE_DIR, f"depth-{fr}.png")
        use_pre_depth = os.path.isfile(depth_override_p)
        if use_pre_depth:
            depth_fn = f"bbunion_depth_{fr}.png"
            _safe_stage_square(depth_override_p, depth_fn, 1024)
        use_depth = True
        wf = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt_name}},
            "2": {"class_type": "LoraLoader", "inputs": {
                "model": ["1", 0], "clip": ["1", 1], "lora_name": lora_name,
                "strength_model": use_lora, "strength_clip": use_lora,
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
        if full_ref_fn and ip_w > 0:
            wf["20"] = {"class_type": "IPAdapterModelLoader", "inputs": {"ipadapter_file": ip_file}}
            wf["21"] = {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"}}
            wf["22"] = {"class_type": "LoadImage", "inputs": {"image": full_ref_fn}}
            wf["23"] = {"class_type": "IPAdapterAdvanced", "inputs": {
                "model": ["2", 0], "ipadapter": ["20", 0], "image": ["22", 0], "clip_vision": ["21", 0],
                "weight": ip_w, "weight_type": wt_type, "combine_embeds": "concat",
                "start_at": 0.0, "end_at": ip_end, "embeds_scaling": "K+V",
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
            ref_tag = "full" if full_ref_fn else "none"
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
                    gmf.ai_clean_frame_file(out_png, prev_png, toonout_p, style="", frame="", skirt=bool(args.skirt), topless=bool(args.topless), body_type="standard")
                except Exception:
                    _build_dark_preview(rgba_im).save(prev_png, "PNG")
            else:
                _build_dark_preview(rgba_im).save(prev_png, "PNG")
        else:
            rgba_im = _cutout_chromakey_rgba(raw_rgb, bg_key)
            rgba_im.save(out_png, "PNG")
            _build_dark_preview(rgba_im).save(prev_png, "PNG")
        done += 1
        if set_progress:
            set_progress(idx)
        if set_last_output:
            set_last_output(out_png)
        if log:
            log(f"[{idx}/{len(frames)}] 완료: {fr} ({time.perf_counter() - t0:.1f}s)")

    return done
