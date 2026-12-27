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


def _compose_mild_hair_neg(hair_prompt: str) -> str:
    hp = (hair_prompt or "").lower()
    negs = []
    if any(k in hp for k in ("two-side up", "twin tail", "twintail", "pigtail")):
        negs.extend(["single ponytail", "ponytail", "short hair", "bob cut", "bun", "braided hair"])
    elif "ponytail" in hp:
        negs.extend(["twintails", "two-side up", "short hair", "bob cut", "bun"])
    elif "bob" in hp or "short hair" in hp:
        negs.extend(["very long hair", "waist-length hair", "ponytail", "twintails"])
    elif "bun" in hp:
        negs.extend(["very long hair", "loose hair", "twintails", "ponytail"])
    if "black hair" in hp and "blonde" not in hp:
        negs.extend(["blonde hair", "brown hair"])
    if "red" not in hp and "tie" in hp:
        negs.append("red hair tie")
    return ", ".join(negs)


def _compose_mild_outfit(args) -> tuple[str, str]:
    pos_parts = []
    neg_parts = []
    if args.topless:
        pos_parts.append("topless, bare chest, nipples")
        neg_parts.append("sports bra, bra, bandeau, bikini top")
    else:
        acc = (args.accent_color or "black").strip()
        pos_parts.append(f"{acc} sports bra")

    if args.skirt:
        sp = (args.skirt_prompt or f"{args.shorts_color or args.accent_color or 'white'} pleated skirt").strip()
        pos_parts.append(sp)
        neg_parts.append("boxing shorts")
    else:
        sc = (args.shorts_color or args.accent_color or "red").strip()
        pos_parts.append(f"{sc} boxing shorts")

    gc = (args.glove_color or args.accent_color or "red").strip()
    pos_parts.append(f"{gc} boxing gloves")
    if args.cuff_color:
        pos_parts.append(f"{args.cuff_color} cuffs")
    if gc.lower() == "white":
        neg_parts.append("black gloves")
    elif gc.lower() == "black":
        neg_parts.append("white gloves")

    bc = (args.boot_color or args.accent_color or "red").strip()
    pos_parts.append(f"{bc} boxing boots")
    if bc.lower() == "white":
        neg_parts.append("black boots")
    elif bc.lower() == "black":
        neg_parts.append("white boots")

    if args.eye_color:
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

    head_ref_fn = ""
    if args.ref_image and os.path.isfile(args.ref_image):
        head_ref_fn = _stage_head_crop_square(args.ref_image, "bbunion_stand_head_ref.png", frac=0.56, size=768)
    idle_anchor_fn = ""
    idle_existing = gmf.motion_frame_path(out_dir, "idle-1")
    if skip_existing and os.path.isfile(idle_existing):
        idle_anchor_fn = _safe_stage_square(idle_existing, "bbunion_idle_anchor.png", 768)

    hair_raw = (args.hair_prompt or "").strip()
    hair_pos = hair_raw
    if any(k in hair_raw.lower() for k in ("two-side up", "twin tail", "twintail")) and "high twin tails" not in hair_raw.lower():
        hair_pos = f"{hair_raw}, (high twin tails:1.15)"
    hair_neg = _compose_mild_hair_neg(hair_raw)
    outfit_pos, outfit_neg = _compose_mild_outfit(args)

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
        pose_desc = FLOOR_ORIENT_DESCS.get(fr, f"facing right, side view, {fr}")
        expr_pos, expr_neg = FRAME_EXPR_MAP.get(mot, ("focused expression", "crying"))
        nsfw_tok = "nsfw, " if args.topless else ""
        # Keep mild weights (1.0~1.15) to avoid WAI v170 CFG skin burn!
        pos = (
            f"bloomblow_motion, 1girl, solo, female boxer, {pose_desc}, {nsfw_tok}"
            f"{expr_pos}, {hair_pos}, {outfit_pos}, "
            "flat color, cel shading, even lighting, simple background, (white background:1.15)"
        )
        neg = ", ".join(filter(None, [
            "bad quality, worst quality, sketch, censor",
            "glow, aura, halo, dramatic lighting",
            "black background, dark background, grey background, gray background",
            outfit_neg, hair_neg, expr_neg,
            "bald, shaved head, bad anatomy, extra arms, extra legs, multiple girls, text, watermark, floating clothes",
        ]))

        use_dual = bool(head_ref_fn and idle_anchor_fn and fr != "idle-1")
        ip_w = min(max(float(args.ip_weight or 0.38), 0.25), 0.42)
        use_lora = min(max(float(args.lora_strength or 0.85), 0.55), 0.95)
        wf = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt_name}},
            "2": {"class_type": "LoraLoader", "inputs": {
                "model": ["1", 0], "clip": ["1", 1], "lora_name": lora_name,
                "strength_model": use_lora, "strength_clip": use_lora,
            }},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 1], "text": pos}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 1], "text": neg}},
            "30": {"class_type": "LoadImage", "inputs": {"image": bald_fn}},
            "31": {"class_type": "DWPreprocessor", "inputs": {
                "image": ["30", 0], "detect_hand": "enable", "detect_body": "enable", "detect_face": "enable",
                "resolution": 1024, "scale_stick_for_xinsr_cn": "enable",
            }},
            "33": {"class_type": "DepthAnythingV2Preprocessor", "inputs": {"image": ["30", 0], "resolution": 1024}},
            "12": {"class_type": "ControlNetLoader", "inputs": {"control_net_name": "xinsir-controlnet-union-sdxl-1.0.safetensors"}},
            "40": {"class_type": "SetUnionControlNetType", "inputs": {"control_net": ["12", 0], "type": "openpose"}},
            "41": {"class_type": "SetUnionControlNetType", "inputs": {"control_net": ["12", 0], "type": "depth"}},
            "13a": {"class_type": "ControlNetApplyAdvanced", "inputs": {
                "positive": ["3", 0], "negative": ["4", 0], "control_net": ["40", 0],
                "image": ["31", 0], "strength": 0.85, "start_percent": 0.0, "end_percent": 0.85,
            }},
            "13b": {"class_type": "ControlNetApplyAdvanced", "inputs": {
                "positive": ["13a", 0], "negative": ["13a", 1], "control_net": ["41", 0],
                "image": ["33", 0], "strength": 0.55, "start_percent": 0.0, "end_percent": 0.72,
            }},
            "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
            "15": {"class_type": "VAEDecode", "inputs": {"samples": ["14", 0], "vae": ["1", 2]}},
            "16": {"class_type": "SaveImage", "inputs": {"images": ["15", 0], "filename_prefix": f"BloomBlowUnion/{fr}"}},
        }
        model_out = ["2", 0]
        if (head_ref_fn or idle_anchor_fn) and ip_w > 0:
            wf["20"] = {"class_type": "IPAdapterModelLoader", "inputs": {"ipadapter_file": ip_file}}
            wf["21"] = {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"}}
            if use_dual:
                wf["22"] = {"class_type": "LoadImage", "inputs": {"image": head_ref_fn}}
                wf["24"] = {"class_type": "LoadImage", "inputs": {"image": idle_anchor_fn}}
                wf["25"] = {"class_type": "ImageBatch", "inputs": {"image1": ["22", 0], "image2": ["24", 0]}}
                ip_img = ["25", 0]
            else:
                wf["22"] = {"class_type": "LoadImage", "inputs": {"image": idle_anchor_fn or head_ref_fn}}
                ip_img = ["22", 0]
            wf["23"] = {"class_type": "IPAdapterAdvanced", "inputs": {
                "model": ["2", 0], "ipadapter": ["20", 0], "image": ip_img, "clip_vision": ["21", 0],
                "weight": ip_w, "weight_type": "style transfer", "combine_embeds": "concat",
                "start_at": 0.0, "end_at": 0.68, "embeds_scaling": "V only",
            }}
            model_out = ["23", 0]

        wf["14"] = {"class_type": "KSampler", "inputs": {
            "model": model_out, "seed": int(args.seed), "steps": 28, "cfg": float(cfg),
            "sampler_name": "euler", "scheduler": "normal",
            "positive": ["13b", 0], "negative": ["13b", 1],
            "latent_image": ["5", 0], "denoise": 1.0,
        }}

        if log:
            ref_tag = "dual" if use_dual else ("anchor" if idle_anchor_fn else ("head" if head_ref_fn else "none"))
            log(f"[{idx}/{len(frames)}] Union Pose+Depth 실행 중: {fr} (ip={ref_tag}@{ip_w:.2f}, seed={args.seed})")
        t0 = time.perf_counter()
        gen_p = _submit_and_wait(wf, "16", is_cancelled=is_cancelled)
        if gen_p is None:
            if log:
                log(f"중지됨 ({done}/{len(frames)})")
            break
        with Image.open(gen_p) as im_g:
            raw_rgb = np.asarray(im_g.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS))
        if fr == "idle-1":
            idle_anchor_fn = _safe_stage_square(raw_rgb, "bbunion_idle_anchor.png", 768)
        rgba_im = _cutout_flat_bg_rgba(raw_rgb)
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
