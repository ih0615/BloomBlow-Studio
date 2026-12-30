"""Reusable local ComfyUI generator for pose-aware behind-body back-hair parts on _bald_base."""

import argparse
import json
import os
import sys
import time
import urllib.request
import uuid
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

STUDIO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDIO_DIR))
import generate_motion_frames as gmf

COMFY_URL = gmf.COMFY_URL
COMFY_INPUT = Path(gmf.COMFY_INPUT)
COMFY_OUTPUT = Path(gmf.COMFY_OUTPUT)
SEED_ROOT = Path(gmf.SEED_ROOT)

DEFAULT_PROMPT = (
    "masterpiece, best quality, 1girl, solo, long straight cobalt blue hair flowing down behind back, "
    "waist-length cobalt blue anime hair, vibrant blue hair, anime cel shading, clean dark lineart, simple white background"
)
DEFAULT_NEG = (
    "lowres, bad quality, worst quality, 2girls, multiple girls, extra face, second face, extra limbs, extra hands, extra body, extra head, background, scenery, "
    "bangs, hair over face, blonde hair, brown hair, black hair, silver hair, white hair, watermark, text"
)
LEFT_FACING = ("hit_hook_big-2", "hit_hook_small-2")
FLOOR_PREFIXES = ("backfall-",)
LEAN_PREFIXES = ("goesdown-", "canvas_rise-")
LEAN_EXACT = ("getup-1", "getup-2")


def queue_and_wait(wf: dict, timeout_s: int = 180) -> Path:
    payload = json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode("utf-8")
    req = urllib.request.Request(f"{COMFY_URL}/prompt", data=payload, headers={"Content-Type": "application/json"})
    pid = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))["prompt_id"]
    for _ in range(timeout_s):
        hist = json.loads(urllib.request.urlopen(f"{COMFY_URL}/history/{pid}").read().decode("utf-8"))
        if pid in hist:
            outs = hist[pid].get("outputs", {})
            for node_out in outs.values():
                imgs = node_out.get("images", [])
                if imgs:
                    fn = imgs[0]["filename"]
                    sub = imgs[0].get("subfolder", "")
                    return COMFY_OUTPUT / sub / fn if sub else COMFY_OUTPUT / fn
        time.sleep(1.0)
    raise TimeoutError(f"ComfyUI prompt {pid} timed out")


def build_behind_mask(fr: str, size: int, anc_fr: dict, hair_m: np.ndarray, body_fg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (zone, inpaint_mask, behind_halfplane) strictly protecting forehead/eyes/body."""
    sx = size / 1254.0
    hm = 0.5 * (np.array(anc_fr["high_L"], np.float32) + np.array(anc_fr["high_R"], np.float32)) * sx
    lm = 0.5 * (np.array(anc_fr["low_L"], np.float32) + np.array(anc_fr["low_R"], np.float32)) * sx
    head_c = 0.5 * (hm + lm)
    vv = lm - hm
    head_h = max(32.0, float(np.linalg.norm(vv)))
    u_up = -(vv / head_h)
    u_rt = np.array([-u_up[1], u_up[0]], dtype=np.float32)
    face_right = fr not in LEFT_FACING
    sgn = (1.0 if u_rt[0] >= 0.0 else -1.0) * (1.0 if face_right else -1.0)
    u_fwd = u_rt * sgn

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    proj_fwd = (xx - head_c[0]) * u_fwd[0] + (yy - head_c[1]) * u_fwd[1]
    proj_up = (xx - head_c[0]) * u_up[0] + (yy - head_c[1]) * u_up[1]

    # Forehead-safe guard: never open the front face/forehead half-plane above the chin
    forehead_block = (proj_fwd > -0.10 * head_h) & (proj_up > -0.55 * head_h)
    behind_ok = ~forehead_block

    hy, hx = np.where(hair_m)
    y_crown = int(hy.min()) if len(hy) else max(0, int(hm[1] - 40))
    y_head = int(hy.mean()) if len(hy) else int(head_c[1])
    x_head = int(hx.mean()) if len(hx) else int(head_c[0])

    zone = np.zeros((size, size), dtype=bool)
    if fr.startswith(FLOOR_PREFIXES):
        y0, y1 = max(0, y_head - 130), min(size, y_head + 150)
        x0, x1 = 0, min(size, x_head + 60)
        zone[y0:y1, x0:x1] = True
        zone &= (proj_fwd <= -0.12 * head_h)
    elif fr.startswith(LEAN_PREFIXES) or fr in LEAN_EXACT:
        y0, y1 = max(0, y_crown - 10), min(size, y_crown + 300)
        if face_right:
            x0, x1 = max(0, x_head - 280), min(size, x_head + 20)
        else:
            x0, x1 = max(0, x_head - 20), min(size, x_head + 280)
        zone[y0:y1, x0:x1] = True
    elif not face_right:
        y0, y1 = max(0, y_crown + 10), min(size, y_crown + 380)
        x0, x1 = max(0, x_head + 10), min(size, x_head + 260)
        zone[y0:y1, x0:x1] = True
    else:
        y0, y1 = max(0, y_crown + 14), min(size, y_crown + 430)
        x0, x1 = max(0, x_head - 250), min(size, x_head - 12)
        zone[y0:y1, x0:x1] = True

    zone &= behind_ok
    back_outer = hair_m & (cv2.dilate((~hair_m).astype(np.uint8), np.ones((19, 19), np.uint8)) > 0)
    hair_seam = back_outer & (proj_fwd <= -0.15 * head_h) & (~body_fg)
    inpaint_m = (zone | hair_seam) & (~body_fg) & ((~hair_m) | hair_seam) & behind_ok
    return zone | hair_seam, inpaint_m, behind_ok


def pose_prompt_for(fr: str, base_prompt: str) -> str:
    if fr.startswith(FLOOR_PREFIXES):
        return f"lying on back, hair spread out straight on floor behind head, {base_prompt}"
    if fr.startswith(LEAN_PREFIXES) or fr in LEAN_EXACT:
        return f"draping behind neck and back toward floor, {base_prompt}"
    return base_prompt


def build_workflow(base_fn: str, mask_fn: str, prompt: str, neg: str, seed: int, lora: str, lora_str: float, ip_fn: str = "", ip_weight: float = 0.50, prefix: str = "LocalHairPart/out") -> dict:
    wf = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "waiIllustriousSDXL_v170.safetensors"}},
        "2": {"class_type": "LoraLoader", "inputs": {"model": ["1", 0], "clip": ["1", 1], "lora_name": lora, "strength_model": lora_str, "strength_clip": lora_str}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 1], "text": prompt}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 1], "text": neg}},
        "5": {"class_type": "LoadImage", "inputs": {"image": base_fn}},
        "6": {"class_type": "LoadImage", "inputs": {"image": mask_fn}},
        "8": {"class_type": "ImageToMask", "inputs": {"image": ["6", 0], "channel": "red"}},
        "9": {"class_type": "VAEEncode", "inputs": {"pixels": ["5", 0], "vae": ["1", 2]}},
        "10": {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["9", 0], "mask": ["8", 0]}},
        "14": {"class_type": "KSampler", "inputs": {
            "model": ["2", 0], "seed": seed, "steps": 28, "cfg": 6.5,
            "sampler_name": "euler", "scheduler": "normal",
            "positive": ["3", 0], "negative": ["4", 0],
            "latent_image": ["10", 0], "denoise": 1.0,
        }},
        "15": {"class_type": "VAEDecode", "inputs": {"samples": ["14", 0], "vae": ["1", 2]}},
        "16": {"class_type": "SaveImage", "inputs": {"images": ["15", 0], "filename_prefix": prefix}},
    }
    if ip_fn:
        wf["20"] = {"class_type": "IPAdapterModelLoader", "inputs": {"ipadapter_file": "ip-adapter-plus_sdxl_vit-h.safetensors"}}
        wf["21"] = {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"}}
        wf["22"] = {"class_type": "LoadImage", "inputs": {"image": ip_fn}}
        wf["23"] = {"class_type": "IPAdapterAdvanced", "inputs": {
            "model": ["2", 0], "ipadapter": ["20", 0], "image": ["22", 0], "clip_vision": ["21", 0],
            "weight": ip_weight, "weight_type": "linear", "combine_embeds": "concat",
            "start_at": 0.0, "end_at": 0.80, "embeds_scaling": "V only",
        }}
        wf["14"]["inputs"]["model"] = ["23", 0]
    return wf


def extract_added_hair(raw_1024: np.ndarray, base_rgb: np.ndarray, body_fg: np.ndarray, zone: np.ndarray) -> np.ndarray:
    diff_l1 = np.abs(raw_1024.astype(np.float32) - base_rgb.astype(np.float32)).mean(axis=-1)
    r = raw_1024[:, :, 0].astype(np.int16)
    g = raw_1024[:, :, 1].astype(np.int16)
    b = raw_1024[:, :, 2].astype(np.int16)
    mx = raw_1024.max(axis=-1).astype(np.int16)
    mn = raw_1024.min(axis=-1).astype(np.int16)

    changed = (diff_l1 > 22.0) & (~body_fg) & zone
    is_blue = changed & ((b - r) >= 15) & ((b - g) >= 5)
    blue_d7 = cv2.dilate(is_blue.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    is_outline = changed & (mx < 120) & blue_d7
    raw_h = is_blue | is_outline
    closed = cv2.morphologyEx(raw_h.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
    raw_h |= closed & (~raw_h) & changed & (mn >= 140)

    n_c, lbl, st, _ = cv2.connectedComponentsWithStats(raw_h.astype(np.uint8), connectivity=8)
    clean_h = np.zeros_like(raw_h)
    for k in range(1, n_c):
        if st[k, cv2.CC_STAT_AREA] >= 60:
            clean_h |= (lbl == k)
    return clean_h


def parse_args():
    p = argparse.ArgumentParser(description="Generate a pose-aware back-hair part pack locally via ComfyUI.")
    p.add_argument("--part-name", required=True)
    p.add_argument("--hair-prompt", default=DEFAULT_PROMPT)
    p.add_argument("--neg-prompt", default=DEFAULT_NEG)
    p.add_argument("--base-part", default="slickback_base")
    p.add_argument("--frames", nargs="+", default=["idle-1"])
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--lora", default=r"bloomblow\bloomblow_motion_wai17_v1.safetensors")
    p.add_argument("--lora-strength", type=float, default=0.85)
    p.add_argument("--ip-ref", default="", help="Optional IP-Adapter ref PNG path; empty auto-crops idle-1 output")
    p.add_argument("--ip-weight", type=float, default=0.50)
    p.add_argument("--out-dir", default="")
    p.add_argument("--contact-sheet", default="")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else (SEED_ROOT / "_hair_parts" / args.part_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    COMFY_INPUT.mkdir(parents=True, exist_ok=True)

    frames = gmf.list_all_frames("_bald_base") if args.frames == ["all"] else args.frames
    # Generate idle-1 first when auto-building the IP-Adapter reference
    if (not args.ip_ref) and ("idle-1" in frames) and frames[0] != "idle-1":
        frames = ["idle-1"] + [f for f in frames if f != "idle-1"]

    short_anc, _ = gmf.load_or_init_anchors("short")
    size = 1024
    ip_fn = ""
    if args.ip_ref:
        ip_fn = f"lhp_ipref_{args.part_name}.png"
        with Image.open(args.ip_ref) as im:
            im.convert("RGB").save(COMFY_INPUT / ip_fn)

    preview_rows: list[tuple[str, np.ndarray, np.ndarray]] = []
    for i, fr in enumerate(frames, start=1):
        t0 = time.time()
        orig_1254, mat_1254, _, _ = gmf._load_seed_rgba_mat("_bald_base", fr, args.base_part)
        bald_1254, _, _, _ = gmf._load_seed_rgba_mat("_bald_base", fr)
        rgba_1024 = np.asarray(Image.fromarray(orig_1254, "RGBA").resize((size, size), Image.Resampling.LANCZOS))
        bald_1024 = np.asarray(Image.fromarray(bald_1254, "RGBA").resize((size, size), Image.Resampling.LANCZOS))
        mat_1024 = np.asarray(Image.fromarray(mat_1254, "RGB").resize((size, size), Image.Resampling.NEAREST))

        wb = Image.new("RGBA", (size, size), (255, 255, 255, 255))
        wb.alpha_composite(Image.fromarray(rgba_1024, "RGBA"))
        base_rgb = np.asarray(wb.convert("RGB"))
        hair_m = gmf.match_colors(mat_1024, [gmf.HAIR_RGB])
        body_fg = bald_1024[:, :, 3] > 90
        zone, inpaint_m, _ = build_behind_mask(fr, size, short_anc["frames"][fr], hair_m, body_fg)

        mask_u8 = cv2.GaussianBlur(np.where(inpaint_m, 255, 0).astype(np.uint8), (9, 9), 0)
        mask_u8[body_fg] = 0
        base_fn = f"lhp_{args.part_name}_{fr}_base.png"
        mask_fn = f"lhp_{args.part_name}_{fr}_mask.png"
        Image.fromarray(base_rgb, "RGB").save(COMFY_INPUT / base_fn)
        Image.fromarray(mask_u8, "L").save(COMFY_INPUT / mask_fn)

        wf = build_workflow(
            base_fn, mask_fn, pose_prompt_for(fr, args.hair_prompt), args.neg_prompt,
            args.seed, args.lora, args.lora_strength, ip_fn=ip_fn, ip_weight=args.ip_weight,
            prefix=f"LocalHairPart/{args.part_name}_{fr}",
        )
        out_p = queue_and_wait(wf)
        with Image.open(out_p) as im:
            raw_1024 = np.asarray(im.convert("RGB").resize((size, size), Image.Resampling.LANCZOS))

        if (not ip_fn) and fr == "idle-1":
            ip_fn = f"lhp_ipref_{args.part_name}.png"
            Image.fromarray(raw_1024, "RGB").crop((150, 80, 720, 650)).save(COMFY_INPUT / ip_fn)

        clean_h = extract_added_hair(raw_1024, base_rgb, body_fg, zone)
        ext_1024 = np.zeros((size, size, 4), dtype=np.uint8)
        ext_1024[clean_h, :3] = raw_1024[clean_h]
        ext_1024[clean_h, 3] = 255
        ext_1254 = np.asarray(Image.fromarray(ext_1024, "RGBA").resize((1254, 1254), Image.Resampling.LANCZOS)).copy()
        ext_1254[bald_1254[:, :, 3] > 90] = 0

        bp_rp, _ = gmf._resolve_hair_part_files(args.base_part, fr)
        with Image.open(bp_rp) as im_bp:
            bp_rgba = np.asarray(im_bp.convert("RGBA"))
        merged = Image.fromarray(ext_1254, "RGBA")
        merged.alpha_composite(Image.fromarray(bp_rgba, "RGBA"))
        merged_arr = np.asarray(merged)
        merged_mat = np.zeros((1254, 1254, 3), dtype=np.uint8)
        merged_mat[merged_arr[:, :, 3] > 30] = gmf.HAIR_RGB

        Image.fromarray(merged_arr, "RGBA").save(out_dir / f"hair-{args.part_name}-{fr}.png")
        Image.fromarray(merged_mat, "RGB").save(out_dir / f"hair-{args.part_name}-{fr}-material.png")

        comp = Image.new("RGBA", (1254, 1254), (255, 255, 255, 255))
        comp.alpha_composite(Image.fromarray(ext_1254, "RGBA"))
        comp.alpha_composite(Image.fromarray(bald_1254, "RGBA"))
        comp.alpha_composite(Image.fromarray(bp_rgba, "RGBA"))
        comp_1024 = np.asarray(comp.convert("RGB").resize((size, size), Image.Resampling.LANCZOS))
        preview_rows.append((fr, raw_1024, comp_1024))
        print(f"[{i}/{len(frames)}] {fr:16s}: added_px={int(clean_h.sum()):5d} ({time.time()-t0:.1f}s)")

    if args.contact_sheet:
        cs_p = Path(args.contact_sheet)
        cs_p.parent.mkdir(parents=True, exist_ok=True)
        cell = 280
        sheet = Image.new("RGB", (len(preview_rows) * cell, 2 * cell), (245, 245, 245))
        d = ImageDraw.Draw(sheet)
        for ci, (fr, r_raw, r_comp) in enumerate(preview_rows):
            a = short_anc["frames"][fr]
            cx = int(round(0.5 * (a["mid_L"][0] + a["mid_R"][0]) * size / 1254.0))
            cy = int(round(0.5 * (a["mid_L"][1] + a["mid_R"][1]) * size / 1254.0))
            csz = 540
            if fr.startswith(FLOOR_PREFIXES):
                dx, dy = 40, 10
            elif fr in LEFT_FACING:
                dx, dy = 80, 90
            else:
                dx, dy = -80, 90
            x0 = max(0, min(size - csz, (cx + dx) - csz // 2))
            y0 = max(0, min(size - csz, (cy + dy) - csz // 2))
            for ri, arr in enumerate([r_raw, r_comp]):
                tile = Image.fromarray(arr[y0:y0+csz, x0:x0+csz], "RGB").resize((cell, cell), Image.Resampling.LANCZOS)
                sheet.paste(tile, (ci * cell, ri * cell))
                d.rectangle([ci * cell, ri * cell, (ci + 1) * cell - 1, (ri + 1) * cell - 1], outline=(180, 180, 180))
                if ri == 0:
                    d.text((ci * cell + 5, ri * cell + 3), fr, fill=(20, 20, 20))
        sheet.save(cs_p)
        print("SAVED_CONTACT_SHEET", cs_p)


if __name__ == "__main__":
    main()
