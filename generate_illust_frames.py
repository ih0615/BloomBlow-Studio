"""Illustration generation, derived expression/fighting-pose cutout, ref extraction, and .bbpack assembly."""

import io
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.request
import uuid
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageChops

import generate_motion_frames as gmf

DEFAULT_ILL_NEG = (
    "lowres, bad anatomy, bad hands, extra arms, extra hands, extra fingers, missing limbs, blurry, "
    "text, watermark, signature, multiple girls, chromatic aberration, color fringing, white outline, blue outline, sticker, "
    "from above, high angle, looking down"
)

FIGHT_POSE_PRESETS = {
    "high_guard": {
        "pos": "fullbody_standing, standing, (full body:1.25), (eye-level:1.25), looking at viewer, shiny skin, guard up, hands raised near chin, slight side turn",
        "neg": "punching, throwing punch, outstretched arm, crouching, crouched, hunched, cowboy shot, cut off",
    },
    "compact_guard": {
        "pos": "fullbody_standing, standing, (full body:1.25), (eye-level:1.25), looking at viewer, shiny skin, guard up, hands raised near chin, knees slightly bent, shoulder-width stance, slight side turn",
        "neg": "punching, throwing punch, outstretched arm, extended arm, arm lowered, hands at waist, narrow shoulders, stiff upright pose, cowboy shot, cut off",
    },
    "lead_guard": {
        "pos": "fullbody_standing, standing, (full body:1.25), (eye-level:1.25), looking at viewer, shiny skin, guard up, outboxer stance, lead hand forward, balanced athletic stance, slight side turn",
        "neg": "punching, throwing punch, outstretched arm, extended arm, hands at waist, squatting, hunched, cowboy shot, cut off",
    },
    "low_guard": {
        "pos": "fullbody_standing, standing, (full body:1.25), (eye-level:1.25), looking at viewer, shiny skin, (one arm lowered down relaxed at side past hip:1.35), other glove raised near chin, asymmetrical arms, wide stance, slight side turn",
        "neg": "punching, throwing punch, outstretched arm, extended arm, symmetrical guard, both hands raised, crouching, hunched, hands on hips, cowboy shot, cut off",
    },
}

DERIVED_SLOTS = [
    ("fighting_pose", "파이팅 스탠딩", "fighting", FIGHT_POSE_PRESETS["high_guard"]["pos"]),
    ("01_neutral", "01 미소(평상)", "expr", "gentle confident slight smile, calm gaze, closed mouth"),
    ("02_talk", "02 말하기(필살)", "expr", "(open mouth, shouting:1.18), spirited confident expression, slightly furrowed determined brows, sharp focused eyes"),
    ("03_angry", "03 진지(분노)", "expr", "angry, furrowed V-shaped eyebrows, sharp focused eyes, downturned mouth, firm frown, closed mouth"),
    ("04_cheer", "04 쾌활(우세)", "expr", "(cheerful bright smile, open mouth happy smile:1.22), sparkling confident gaze"),
    ("05_flat", "05 무표정(중립)", "expr", "calm neutral expression, natural open eyes, relaxed eyebrows, composed gaze, straight neutral closed mouth"),
    ("06_pinch", "06 위기(핀치)", "expr", "worried strained expression, slightly furrowed brows, sweat drop, parted lips"),
    ("07_hit", "07 피격(다운)", "expr", "(closed eyes, squeezed shut eyes:1.28), (clenched teeth, pained grimace:1.18), furrowed knit eyebrows, tense pained expression, blush, sweat"),
    ("08_joy", "08 환희(KO승)", "expr", "(closed eyes, happy curved closed eyes:1.30), wide relieved joyful smile, light blush"),
]

_BOILERPLATE_TAGS = {
    "bloomblow_illust", "bloomblow_motion", "1girl", "solo", "female boxer",
    "fullbody_standing", "full body", "standing", "fighting_pose", "fighting stance",
    "looking at viewer", "looking ahead", "focused gaze", "facing right", "facing left",
    "simple background", "white background",
}

_LOWER_AND_HAND_KEYS = (
    "shorts", "skirt", "pants", "trousers", "jeans", "leggings", "tights",
    "pantyhose", "stockings", "thighhighs", "socks", "kneehighs", "trunks", "spats",
    "waistband", "boots", "shoes", "sneakers", "heels", "sandals", "footwear",
    "laces", "shoelace", "gloves", "legs", "thighs", "ankles", "feet",
    "fullbody", "full body", "standing",
)

CUSTOM_PART_KEYS = ("body_tags", "hair", "eyes", "top", "bottom", "gloves", "boots", "extra")
BODY_PROMPT_TAGS = {
    "standard": "",
    "slim": "slim",
    "slender": "slender, thin",
}

_BODY_EXTRA_KEYS = (
    "flat chest", "small breasts", "medium breasts", "large breasts", "huge breasts",
    "gigantic breasts", "slender", "slim", "thin", "petite", "curvy", "voluptuous",
    "plump", "chubby", "wide hips", "narrow hips", "thick thighs", "slim waist",
    "narrow waist", "muscular", "toned", "athletic", "abs", "tall", "loli",
)


def split_top_level_tags(text: str) -> list[str]:
    """Split comma-separated tags without breaking parenthesized weights like (large breasts:1.15)."""
    out, buf, depth = [], [], 0
    for ch in str(text or ""):
        if ch == "(":
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
        if ch == "," and depth == 0:
            tok = "".join(buf).strip()
            if tok:
                out.append(tok)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        out.append(tail)
    return out


def split_body_tags(extra_text: str) -> tuple[str, str]:
    """Partition extra tags into (body_tags_csv, non_body_extra_csv) for SDXL Chunk-1 placement."""
    body_out, other_out = [], []
    for tok in split_top_level_tags(extra_text):
        core = re.sub(r"^\((.+):[0-9.]+\)$", r"\1", tok).strip().lower()
        if any(k in core for k in _BODY_EXTRA_KEYS):
            body_out.append(tok)
        else:
            other_out.append(tok)
    return ", ".join(body_out), ", ".join(other_out)


def normalize_body_type(val: str | None = "standard") -> str:
    b = str(val or "standard").strip().lower()
    return b if b in BODY_PROMPT_TAGS else "standard"


_HAIR_CHUNK_KEYS = (
    "hair", "bang", "twin", "pony", "braid", "bun", "curl", "wave", "straight",
    "drill", "hime", "ahoge", "ribbon", "scrunchie", "side up", "side-up",
    "half up", "half-up", "pigtail", "updo", "blonde", "brunette",
)
_BOTTOM_CHUNK_KEYS = (
    "shorts", "skirt", "pants", "trousers", "jeans", "leggings", "tights",
    "pantyhose", "stockings", "thighhighs", "socks", "kneehighs", "trunks", "spats", "waistband",
)
_TOP_CHUNK_KEYS = (
    "sports bra", "bra", "bandeau", "sarashi", "chest wrap", "bikini top", "tank top", "shirt", "vest", "top",
)


def parse_custom_parts(custom_prompt: str = "", raw_parts: dict | None = None) -> dict:
    """Normalize structured character parts or split a legacy flat prompt into named parts."""
    if isinstance(raw_parts, dict) and (any(str(raw_parts.get(k) or "").strip() for k in CUSTOM_PART_KEYS) or "topless" in raw_parts or "body" in raw_parts):
        out = {k: str(raw_parts.get(k) or "").strip() for k in CUSTOM_PART_KEYS}
        out["hair_back"] = str(raw_parts.get("hair_back") or "").strip()
        out["hair_bangs"] = str(raw_parts.get("hair_bangs") or "").strip()
        out["topless"] = bool(raw_parts.get("topless", False)) or gmf.detect_topless(out["top"])
        out["body"] = normalize_body_type(raw_parts.get("body"))
        return out

    buckets: dict[str, list[str]] = {k: [] for k in CUSTOM_PART_KEYS}
    topless = False
    body = "standard"
    for raw in (custom_prompt or "").split(","):
        c = raw.strip()
        if not c:
            continue
        cl = c.lower()
        if cl in ("slender", "thin", "slim"):
            if cl in ("slender", "thin"):
                body = "slender"
            elif body == "standard":
                body = "slim"
            continue
        if any(w in cl for w in ("slender", "skinny", "narrow waist", "thin arms")):
            body = "slender"
        elif re.search(r"\bslim\b", cl) and body == "standard":
            body = "slim"
        if gmf.detect_topless(cl):
            topless = True
            if cl in gmf.NO_BRA_KEYS or cl == "bare chest":
                continue
        if "eyes" in cl or re.search(r"\beye\b", cl):
            buckets["eyes"].append(c)
        elif "glove" in cl or "cuff" in cl:
            buckets["gloves"].append(c)
        elif any(w in cl for w in ("boot", "shoe", "sneaker", "heel", "sandal", "footwear")):
            buckets["boots"].append(c)
        elif any(w in cl for w in _BOTTOM_CHUNK_KEYS):
            buckets["bottom"].append(c)
        elif any(w in cl for w in _TOP_CHUNK_KEYS):
            buckets["top"].append(c)
        elif any(k in cl for k in _HAIR_CHUNK_KEYS):
            buckets["hair"].append(c)
        else:
            buckets["extra"].append(c)
    out = {k: ", ".join(v) for k, v in buckets.items()}
    out["topless"] = topless
    out["body"] = body
    return out


def _emph_color_part(text: str, main_w: float, trim_w: float) -> str:
    """Apply CLIP attention weights to colored clothing/gear parts so adjacent parts do not bleed colors."""
    t = (text or "").strip()
    if not t or ":" in t or not gmf.first_color_name(t):
        return t
    if " with " in t.lower():
        main_p, rest_p = re.split(r"\bwith\b", t, maxsplit=1, flags=re.IGNORECASE)
        mp, rp = main_p.strip(), rest_p.strip()
        if mp.lower().startswith("navy "):
            mp = f"dark blue, {mp}"
        return f"({mp}:{main_w:.2f}), ({rp}:{trim_w:.2f})" if trim_w > 1.06 else f"({mp}:{main_w:.2f}), {rp}"
    if "," in t and any(w in t.lower() for w in ("waistband", "trim", "laces")):
        head_p, tail_p = t.split(",", 1)
        hp, tp = head_p.strip(), tail_p.strip()
        if hp.lower().startswith("navy "):
            hp = f"dark blue, {hp}"
        return f"({hp}:{main_w:.2f}), ({tp}:{trim_w:.2f})" if trim_w > 1.06 else f"({hp}:{main_w:.2f}), {tp}"
    if t.lower().startswith("navy "):
        t = f"dark blue, {t}"
    return f"({t}:{main_w:.2f})"


PRESET_RULES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "preset_rules.json")
_PRESET_RULE_GROUPS = ("hair", "eyes", "gloves", "top", "bottom", "boots", "body", "extra", "fight")


def load_preset_rules() -> dict:
    """Load user-configured preset expansion rules and custom preset buttons from preset_rules.json."""
    empty = {"rules": [], "custom_presets": []}
    if not os.path.isfile(PRESET_RULES_PATH):
        return empty
    try:
        with open(PRESET_RULES_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return empty
        rules = data.get("rules") if isinstance(data.get("rules"), list) else []
        custom = data.get("custom_presets") if isinstance(data.get("custom_presets"), list) else []
        return {"rules": rules, "custom_presets": custom}
    except Exception:
        return empty


def save_preset_rules(data: dict) -> dict:
    """Validate and atomically persist preset_rules.json."""
    raw_rules = data.get("rules") if isinstance(data.get("rules"), list) else []
    raw_custom = data.get("custom_presets") if isinstance(data.get("custom_presets"), list) else []
    clean_rules = []
    for r in raw_rules:
        if not isinstance(r, dict):
            continue
        grp = str(r.get("group") or "").strip().lower()
        trig = str(r.get("trigger") or "").strip()
        if grp not in _PRESET_RULE_GROUPS or not trig:
            continue
        clean_rules.append({
            "id": str(r.get("id") or f"r_{grp}_{abs(hash(trig)) % 100000}").strip()[:64],
            "group": grp,
            "trigger": trig[:120],
            "positive": str(r.get("positive") or "").strip()[:600],
            "negative": str(r.get("negative") or "").strip()[:600],
        })
    clean_custom = []
    for c in raw_custom:
        if not isinstance(c, dict):
            continue
        grp = str(c.get("group") or "").strip().lower()
        lbl = str(c.get("label") or "").strip()
        val = str(c.get("value") or "").strip()
        if grp not in _PRESET_RULE_GROUPS or not lbl or not val:
            continue
        clean_custom.append({
            "id": str(c.get("id") or f"c_{grp}_{abs(hash(lbl + val)) % 100000}").strip()[:64],
            "group": grp,
            "section": str(c.get("section") or "사용자 추가").strip()[:40],
            "label": lbl[:60],
            "value": val[:200],
            "nsfw": bool(c.get("nsfw", False)),
        })
    payload = {"rules": clean_rules, "custom_presets": clean_custom}
    tmp = PRESET_RULES_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, PRESET_RULES_PATH)
    return payload


def dedupe_prompt_tags(*chunks: str) -> str:
    """Merge comma-separated prompt chunks, dropping duplicate tags (keeping the higher weight when identical)."""
    entries: list[tuple[str, float, str]] = []
    idx_map: dict[str, int] = {}
    for chunk in chunks:
        if not chunk:
            continue
        for tok in split_top_level_tags(str(chunk)):
            m = re.match(r"^\((.+):([0-9]+(?:\.[0-9]+)?)\)$", tok)
            if m:
                core = re.sub(r"\s+", " ", m.group(1).strip()).lower()
                w = float(m.group(2))
            else:
                core = re.sub(r"\s+", " ", tok.strip()).lower()
                w = 1.0
            if not core:
                continue
            if core in idx_map:
                ei = idx_map[core]
                if w > entries[ei][1]:
                    entries[ei] = (core, w, tok)
            else:
                idx_map[core] = len(entries)
                entries.append((core, w, tok))
    return ", ".join(t for _, _, t in entries)


def _part_tokens_lower(text: str) -> list[str]:
    out = []
    for tok in split_top_level_tags(text):
        core = re.sub(r"^\((.+):[0-9.]+\)$", r"\1", tok).strip().lower()
        if core:
            out.append(core)
    return out


def apply_preset_rules(parts_obj: dict, rules_data: dict | None = None) -> tuple[str, str]:
    """Evaluate user-configured preset_rules.json rules against character parts and return (extra_pos, extra_neg)."""
    data = rules_data if isinstance(rules_data, dict) else load_preset_rules()
    rules = data.get("rules") if isinstance(data.get("rules"), list) else []
    if not rules:
        return "", ""
    field_map = {
        "hair": parts_obj.get("hair", ""),
        "eyes": parts_obj.get("eyes", ""),
        "gloves": parts_obj.get("gloves", ""),
        "top": parts_obj.get("top", ""),
        "bottom": parts_obj.get("bottom", ""),
        "boots": parts_obj.get("boots", ""),
        "body": parts_obj.get("body_tags", ""),
        "extra": parts_obj.get("extra", ""),
        "fight": parts_obj.get("_fight_pose", ""),
    }
    pos_out, neg_out = [], []
    seen_pos, seen_neg = set(), set()
    for r in rules:
        if not isinstance(r, dict):
            continue
        grp = str(r.get("group") or "").strip().lower()
        trig = str(r.get("trigger") or "").strip().lower()
        if not grp or not trig:
            continue
        val_txt = str(field_map.get(grp) or "")
        tokens = _part_tokens_lower(val_txt)
        if not any(trig == t or trig in t for t in tokens):
            continue
        for tok in split_top_level_tags(str(r.get("positive") or "")):
            tl = tok.lower()
            if tl and tl not in seen_pos:
                seen_pos.add(tl)
                pos_out.append(tok)
        for tok in split_top_level_tags(str(r.get("negative") or "")):
            tl = tok.lower()
            if tl and tl not in seen_neg:
                seen_neg.add(tl)
                neg_out.append(tok)
    return ", ".join(pos_out), ", ".join(neg_out)


def join_custom_parts(
    parts: dict,
    include_lower: bool = True,
    emphasize_parts: bool = False,
    garments_first: bool = False,
    balanced: bool = False,
) -> str:
    """Assemble comma-separated character prompt from structured parts, optionally weighting part colors."""
    body_tag = BODY_PROMPT_TAGS[normalize_body_type(parts.get("body"))]
    explicit_body = str(parts.get("body_tags") or "").strip()
    extra_body, extra_other = split_body_tags(parts.get("extra", ""))
    if not include_lower:
        if explicit_body:
            explicit_body = ", ".join(p for p in split_top_level_tags(explicit_body) if not any(w in p.lower() for w in _LOWER_AND_HAND_KEYS))
        if extra_body:
            extra_body = ", ".join(p for p in split_top_level_tags(extra_body) if not any(w in p.lower() for w in _LOWER_AND_HAND_KEYS))
    body_front = ", ".join(s for s in (body_tag, explicit_body, extra_body) if s and s.strip())
    raw_hair = parts.get("hair", "")
    if (parts.get("hair_back") or "").strip():
        raw_hair = gmf.compose_modular_hair_prompt(raw_hair, parts.get("hair_back", ""), parts.get("hair_bangs", ""))
    hair = gmf.normalize_hair_prompt(raw_hair)
    if emphasize_parts and hair:
        if ":" not in hair:
            hair = re.sub(
                r"\b(?:(?:light|dark|pale|deep|bright|pastel|ash|platinum|golden|silver|chestnut|strawberry|dirty|warm|cool|neon|vibrant)\s+)?(?:black|white|silver|grey|gray|blonde|yellow|brown|brunette|chestnut|auburn|red|crimson|scarlet|pink|rose|magenta|orange|ginger|copper|blue|navy|cyan|aqua|teal|turquoise|green|emerald|mint|purple|violet|lavender|indigo)\s+hair\b",
                rf"(\g<0>:{1.22 if balanced else 1.28:.2f})",
                hair,
                count=1,
                flags=re.IGNORECASE,
            )
        tie_col = gmf._extract_tie_color(hair)
        if tie_col:
            hair = re.sub(
                rf"\b{re.escape(tie_col)}\s+(?:hair\s+)?(?:ribbon|bow|hairband|hair\s+tie)s?\b",
                rf"(\g<0>:{1.20 if balanced else 1.28:.2f})",
                hair,
                flags=re.IGNORECASE,
            )
    top_w = (1.18, 1.15) if balanced else (1.30, 1.10)
    bot_w = (1.18, 1.24) if balanced else (1.30, 1.26)
    sub_w = (1.15, 1.20) if balanced else (1.25, 1.15)
    top_raw = str(parts.get("top") or "").strip()
    top_str = (top_raw or "topless") if parts.get("topless") else (
        _emph_color_part(top_raw, *top_w) if (emphasize_parts and top_raw) else top_raw
    )
    bot_str, glv_str, bts_str = "", "", ""
    if include_lower:
        bot_str, glv_str, bts_str = parts.get("bottom", ""), parts.get("gloves", ""), parts.get("boots", "")
        if emphasize_parts:
            bot_str = _emph_color_part(bot_str, *bot_w)
            glv_str = _emph_color_part(glv_str, *sub_w)
            bts_str = _emph_color_part(bts_str, *sub_w)
    if include_lower:
        seq = [body_front, parts.get("eyes", ""), top_str, bot_str, hair, glv_str, bts_str] if garments_first else [
            body_front, top_str, bot_str, hair, parts.get("eyes", ""), glv_str, bts_str
        ]
    else:
        # Bust shots (expressions): keep hair/eyes before topless so LoRA stays right-facing 3/4 with zero glove bleed.
        seq = [hair, parts.get("eyes", ""), body_front, top_str]
    if extra_other:
        ext = extra_other
        if not include_lower:
            ext = ", ".join(p for p in split_top_level_tags(ext) if p and not any(w in p.lower() for w in _LOWER_AND_HAND_KEYS))
        elif balanced and ext:
            ext = ", ".join(f"({p}:1.18)" if ":" not in p else p for p in split_top_level_tags(ext) if p)
        if ext:
            seq.append(ext)
    return ", ".join(s.strip() for s in seq if s and s.strip())


def _illust_consistency_negs(parts_obj: dict, custom_str: str, include_lower: bool = True) -> str:
    """Return compact consistency negative guards kept within CLIP's high-weight chunk."""
    cust_low = custom_str.lower()
    negs = []
    if "choker" not in cust_low and "collar" not in cust_low:
        negs.append("choker, neck ribbon, collar")
    if not any(k in cust_low for k in ("animal ear", "cat ear", "fox ear", "wolf ear", "bunny ear", "dog ear", "horns")):
        negs.append("animal ears, wolf ears, fox ears, cat ears, tail")
    # Put direct hair-color conflicts in Chunk 1 before longer outfit/skirt guards
    hair_txt = (parts_obj.get("hair") or "").strip().lower()
    hair_col = gmf.first_color_name(hair_txt, gmf.EXTRA_HAIR_COLORS)
    if hair_col:
        light_fam = {"white", "silver", "grey", "gray", "ash", "platinum"}
        brown_fam = {"brown", "brunette", "chestnut", "auburn"}
        skip_hair = light_fam if hair_col in light_fam else (brown_fam if hair_col in brown_fam else {hair_col})
        tie_c = gmf._extract_tie_color(hair_txt)
        garment_cols = [
            tie_c,
            *(gmf.first_color_name((parts_obj.get(k) or "").lower(), gmf.CLOTH_COLOR_ALIASES) for k in ("top", "bottom", "gloves", "boots")),
        ]
        conflict_cols = [c for c in garment_cols if c and c not in skip_hair]
        for stray in list(dict.fromkeys([*conflict_cols, "blue", "black", "white", "silver", "blonde", "brown", "red", "pink"])):
            if stray not in skip_hair:
                tag = f"({stray} hair:1.25)" if stray in conflict_cols else f"{stray} hair"
                if tag not in negs:
                    negs.append(tag)
    if any(k in hair_txt for k in ("ribbon", "bow", "hairband", "hair tie")):
        tie_col = gmf._extract_tie_color(hair_txt)
        if tie_col:
            white_fam = {"white", "silver", "grey", "gray"}
            skip_rib = white_fam if tie_col in white_fam else {tie_col}
            for stray in ("red", "white", "black", "blue", "pink", "yellow", "green", "purple"):
                if stray not in skip_rib:
                    negs.append(f"{stray} ribbon")
    bot_txt = (parts_obj.get("bottom") or "").strip().lower()
    if include_lower and "skirt" in bot_txt:
        negs.append("(shorts:1.35), (boxing trunks, trunks:1.25), multicolored skirt, belt buckle, belt patch, (overskirt, apron:1.30)")
        main_bot = re.split(r"\bwith\b", bot_txt, maxsplit=1)[0]
        bot_col = gmf.first_color_name(main_bot, gmf.CLOTH_COLOR_ALIASES)
        if bot_col:
            skip = {"navy"} if bot_col == "navy" else ({"blue", "cyan", "teal", "aqua"} if bot_col in ("blue", "cyan", "teal", "aqua") else {bot_col})
            # Put colors already used by top/gloves/boots first so CLIP Chunk 1 blocks garment-to-skirt color bleed
            other_cols = [
                gmf.first_color_name((parts_obj.get(k) or "").lower(), gmf.CLOTH_COLOR_ALIASES)
                for k in ("top", "gloves", "boots")
            ]
            ordered_strays = list(dict.fromkeys([
                *(c for c in other_cols if c and c not in skip),
                "white", "red", "black", "pink", "blue", "navy", "teal", "cyan",
            ]))
            for stray in ordered_strays:
                if stray not in skip:
                    # Strongly suppress garment-to-skirt bleed when top/gloves/boots use a different bright hue
                    negs.append(f"({stray} skirt:1.30)" if stray in other_cols else f"{stray} skirt")
            sec_wb = gmf._rgb_to_label(gmf._infer_secondary_color(bot_txt, gmf.CLOTH_COLOR_ALIASES.get(bot_col)))
            if sec_wb and sec_wb != bot_col and "waistband" in bot_txt:
                negs.append(f"({bot_col} waistband:1.25)")
            if "red" not in bot_txt:
                negs.append("red waistband")
    return ", ".join(negs)

SEED_MOTION_IDS = (
    "idle", "step", "back", "sway", "ducking", "guard_low", "guard_high",
    "jab", "straight", "body", "hook", "right_upper", "hit_small",
    "hit_hook_small", "hit_bit", "hit_hook_big", "hit_body", "goesdown",
    "backfall", "getup", "canvas_rise", "lose", "win", "down_appeal",
)

BBPACK_ARCHETYPES = {
    "balance": (
        {"Toughness": 60, "Stamina": 60, "Power": 60, "Speed": 60, "Technic": 60, "Defense": 60, "Spirit": 60, "Sense": 60},
        {"Jab": 60, "Straight": 60, "Body": 60, "Hook": 60, "Uppercut": 60, "Guard": 60, "Footwork": 60, "Slip": 60, "Counter": 60},
    ),
    "speed": (
        {"Toughness": 48, "Stamina": 66, "Power": 50, "Speed": 82, "Technic": 64, "Defense": 56, "Spirit": 54, "Sense": 60},
        {"Jab": 80, "Straight": 62, "Body": 50, "Hook": 52, "Uppercut": 44, "Guard": 52, "Footwork": 82, "Slip": 64, "Counter": 54},
    ),
    "power": (
        {"Toughness": 66, "Stamina": 56, "Power": 84, "Speed": 50, "Technic": 52, "Defense": 54, "Spirit": 68, "Sense": 50},
        {"Jab": 48, "Straight": 74, "Body": 62, "Hook": 80, "Uppercut": 74, "Guard": 56, "Footwork": 42, "Slip": 46, "Counter": 58},
    ),
    "technic": (
        {"Toughness": 52, "Stamina": 60, "Power": 54, "Speed": 62, "Technic": 84, "Defense": 70, "Spirit": 50, "Sense": 48},
        {"Jab": 74, "Straight": 70, "Body": 66, "Hook": 60, "Uppercut": 52, "Guard": 72, "Footwork": 60, "Slip": 46, "Counter": 40},
    ),
    "tough": (
        {"Toughness": 84, "Stamina": 76, "Power": 60, "Speed": 44, "Technic": 48, "Defense": 52, "Spirit": 72, "Sense": 44},
        {"Jab": 50, "Straight": 60, "Body": 78, "Hook": 66, "Uppercut": 60, "Guard": 74, "Footwork": 40, "Slip": 38, "Counter": 74},
    ),
    "counter": (
        {"Toughness": 50, "Stamina": 58, "Power": 62, "Speed": 64, "Technic": 66, "Defense": 66, "Spirit": 42, "Sense": 72},
        {"Jab": 56, "Straight": 68, "Body": 48, "Hook": 62, "Uppercut": 56, "Guard": 50, "Footwork": 58, "Slip": 76, "Counter": 66},
    ),
}

SEED_DEFAULT_COLORS = {
    "1": "#252630", "2": "#D6A65D", "3": "#F4E8D1", "4": "#D85F45",
    "5": "#D85F45", "6": "#F4E8D1", "7": "#F4E8D1", "8": "#D85F45",
    "9": "#D85F45", "10": "#F4E8D1", "11": "#3F9FA8", "12": None,
}


def _skin_pixel_mask(rgb: np.ndarray, fg_mask: np.ndarray | None = None) -> np.ndarray:
    """Return boolean mask of anime peach/fair/warm skin pixels while excluding yellow ribbons, pink skirts, and red gloves."""
    r, g, b = rgb[:, :, 0].astype(np.int16), rgb[:, :, 1].astype(np.int16), rgb[:, :, 2].astype(np.int16)
    fg = fg_mask if fg_mask is not None else np.any(rgb < 248, axis=-1)
    return fg & (r >= 165) & ((r - g) >= 6) & ((r - g) <= 85) & ((r - b) >= 14) & ((r - b) <= 140) & ((g - b) >= 4) & ((g - b) <= 65)


def _measure_skin_lab(im: Image.Image) -> np.ndarray | None:
    """Measure median CIE Lab skin color `(L, a, b)` from a standing/reference illustration."""
    rgba = np.asarray(im.convert("RGBA"))
    skin = _skin_pixel_mask(rgba[:, :, :3], (rgba[:, :, 3] > 128) & np.any(rgba[:, :, :3] < 248, axis=-1))
    if int(skin.sum()) < 200:
        return None
    lab = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    return np.median(lab[skin], axis=0)


def _align_skin_tone(im: Image.Image, target_lab: np.ndarray | None, strength: float = 0.95) -> Image.Image:
    """Align generated image skin Lab median toward the character's standing reference skin tone without touching hair."""
    if target_lab is None:
        return im
    rgba = np.asarray(im.convert("RGBA")).copy()
    rgb = rgba[:, :, :3]
    fg = (rgba[:, :, 3] > 128) & np.any(rgb < 248, axis=-1)
    skin = _skin_pixel_mask(rgb, fg)
    if int(skin.sum()) < 200:
        return im
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    delta = (target_lab - np.median(lab[skin], axis=0)) * float(strength)
    delta[0] = float(np.clip(delta[0], -30.0, 32.0))
    delta[1] = float(np.clip(delta[1], -16.0, 16.0))
    delta[2] = float(np.clip(delta[2], -16.0, 16.0))
    # Keep tone shift strictly inside skin pixels so adjacent silver/dark hair stays untouched
    soft = cv2.GaussianBlur(skin.astype(np.uint8) * 255, (5, 5), 0).astype(np.float32) / 255.0
    soft = np.where(skin, soft, 0.0)[:, :, None]
    lab_new = np.clip(lab + delta.reshape(1, 1, 3) * soft, 0.0, 255.0).astype(np.uint8)
    rgba[:, :, :3] = cv2.cvtColor(lab_new, cv2.COLOR_LAB2RGB)
    return Image.fromarray(rgba, mode="RGBA") if im.mode == "RGBA" else Image.fromarray(rgba[:, :, :3], mode="RGB")


def _head_facing_delta(rgb: np.ndarray, fg_mask: np.ndarray | None = None) -> float:
    """Return normalized `(skin_cx - hair_cx) / w` in the upper head band; positive means facing right."""
    h, w = rgb.shape[:2]
    y0, y1 = int(h * 0.12), max(int(h * 0.12) + 1, int(h * 0.48))
    top_rgb = rgb[y0:y1]
    fg = fg_mask[y0:y1] if fg_mask is not None else np.any(top_rgb < 245, axis=-1)
    skin = _skin_pixel_mask(top_rgb, fg)
    # Exclude bright neutral gloves (e.g. white boxing gloves on the right edge) from shifting hair_cx.
    lum = top_rgb.mean(axis=-1)
    sat = top_rgb.max(axis=-1) - top_rgb.min(axis=-1)
    is_white_glove = (lum > 195) & (sat < 30)
    hair = fg & (~skin) & (~is_white_glove)
    if not np.any(skin) or not np.any(hair):
        return 0.0
    return float(np.where(skin)[1].mean() - np.where(hair)[1].mean()) / max(1, w)


def _defringe_white_rgba(rgba: np.ndarray) -> np.ndarray:
    """Remove outer white studio halo and bleed nearest solid foreground RGB into semi-transparent edge pixels."""
    out = rgba.astype(np.float32).copy()
    rgb = out[:, :, :3]
    a = out[:, :, 3] / 255.0
    lum = rgb.mean(axis=-1)
    mn = rgb.min(axis=-1)
    mx = rgb.max(axis=-1)
    is_bright_neutral = (lum >= 128.0) & ((mx - mn) <= 36.0) & ((rgb[:, :, 0] - rgb[:, :, 2]) <= 16.0)

    # Fade 1-2px bright white anti-aliased fringe sitting just outside dark ink outlines or dark hair
    for ksz in (3, 5):
        bg = a <= 0.15
        outer = (~bg) & (cv2.dilate(bg.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        dark_ink = (a >= 0.68) & (lum < 130.0)
        near_ink = cv2.dilate(dark_ink.astype(np.uint8), np.ones((ksz, ksz), np.uint8)) > 0
        halo = outer & near_ink & is_bright_neutral
        if np.any(halo):
            a[halo] = np.minimum(a[halo], np.clip((212.0 - lum[halo]) / 92.0, 0.0, 1.0))

    # Un-premultiply remaining semi-transparent border pixels from white background, then bleed nearest solid interior color
    semi = (a > 0.03) & (a < 0.95)
    if np.any(semi):
        sa = a[semi, None]
        rgb[semi] = np.clip((rgb[semi] - (1.0 - sa) * 255.0) / np.maximum(sa, 0.14), 0.0, 255.0)

    solid = a >= 0.90
    edge = (a > 0.01) & (a < 0.90)
    if np.any(solid) and np.any(edge):
        # cv2.distanceTransformWithLabels maps every edge pixel to its closest solid (a >= 0.90) pixel coordinate
        dist, labels = cv2.distanceTransformWithLabels(
            (~solid).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
        )
        sy, sx = np.where(solid)
        lut = np.zeros((len(sy) + 1, 3), dtype=np.float32)
        lut[1:] = rgb[sy, sx]
        near_edge = edge & (dist <= 5.0) & (labels > 0) & (labels <= len(sy))
        if np.any(near_edge):
            n_rgb = lut[labels[near_edge]]
            w = np.clip((0.90 - a[near_edge]) / 0.45, 0.45, 1.0)
            # Completely replace bright fringe RGB whenever the nearest solid interior is dark ink/hair
            dark_pull = (rgb[near_edge].mean(axis=-1) > 125.0) & (n_rgb.mean(axis=-1) < 120.0)
            w = np.where(dark_pull, 1.0, w)[:, None]
            rgb[near_edge] = rgb[near_edge] * (1.0 - w) + n_rgb * w

    rgb[a <= 0.01] = 0.0
    out[:, :, :3] = np.clip(rgb, 0.0, 255.0)
    out[:, :, 3] = np.clip(a * 255.0, 0.0, 255.0)
    return out.astype(np.uint8)


def _calibrate_game_vibrancy(rgba: np.ndarray, target_skin_sat: float = 82.0, contrast: float = 1.06) -> np.ndarray:
    """Adaptively lift washed-out skin/color vibrancy toward native BloomBlow richness while keeping neutral whites/silvers/blacks untouched."""
    arr = rgba.copy()
    fg = arr[:, :, 3] > 10
    if not np.any(fg):
        return arr
    rgb = arr[:, :, :3]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    skin = fg & (rgb[:, :, 0] > 165) & ((rgb[:, :, 0].astype(np.int16) - rgb[:, :, 2].astype(np.int16)) >= 12)
    cur_skin = float(hsv[skin, 1].mean()) if np.any(skin) else 75.0
    k = float(np.clip((target_skin_sat / max(24.0, cur_skin)) - 1.0, 0.12, 1.10))
    s = hsv[:, :, 1]
    gate = np.clip((s - 12.0) / 16.0, 0.0, 1.0)
    s_new = np.clip(s * (1.0 + k * gate * np.clip(1.15 - (s / 255.0), 0.25, 1.15)), 0.0, 245.0)
    hsv[:, :, 1] = np.where(fg, s_new, s)
    v = hsv[:, :, 2] / 255.0
    v_new = np.where(fg & (v < 0.94), np.power(np.clip(v, 0.0, 1.0), contrast), v)
    hsv[:, :, 2] = np.clip(v_new * 255.0, 0.0, 255.0)
    arr[:, :, :3] = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)
    return arr


def _resolve_rembg_models(comfy_dir: str = "") -> tuple[str | None, str | None]:
    """Locate birefnet-toonout.onnx (falling back to BiRefNet_lite) and isnet-anime.onnx."""
    cd = comfy_dir
    if not cd:
        cfg_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "studio_config.json")
        if os.path.isfile(cfg_p):
            try:
                with open(cfg_p, encoding="utf-8") as cf:
                    cd = (json.load(cf).get("comfy_dir") or "").strip()
            except Exception:
                cd = ""
    biref = gmf.find_rembg_model(cd, "birefnet-toonout.onnx") or gmf.find_rembg_model(cd, "BiRefNet_lite.onnx")
    isnet = gmf.find_rembg_model(cd, "isnet-anime.onnx")
    return biref, isnet


def _refine_head_fg_prob(
    rgb_im: Image.Image,
    rgb: np.ndarray,
    pb: np.ndarray,
    biref_p: str,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Run a 2nd-pass BiRefNet-ToonOut inference on the cropped head/hair region to resolve tight hair pockets."""
    h, w = rgb.shape[:2]
    fbox = _detect_face_box(rgb)
    if fbox:
        fx0, fy0, fx1, fy1 = fbox
        side = min(w, h, max(int(h * 0.50), int((fy1 - fy0) * 2.8)))
        hx0 = max(0, min(w - side, (fx0 + fx1) // 2 - side // 2))
        hy0 = max(0, min(h - side, fy0 - int(side * 0.35)))
    else:
        side = min(w, int(h * 0.55))
        hx0 = max(0, (w - side) // 2)
        hy0 = 0
    hx1, hy1 = hx0 + side, hy0 + side
    if side < 128:
        return pb, (hx0, hy0, hx1, hy1)

    try:
        pb_head = gmf.predict_fg_prob(rgb_im.crop((hx0, hy0, hx1, hy1)), biref_p, std_norm=True, use_sigmoid=True)
    except Exception:
        return pb, (hx0, hy0, hx1, hy1)

    # Feather crop borders so 2nd-pass edges blend without seams into the full-frame mask
    m = max(12, side // 16)
    wx = np.ones(side, dtype=np.float32)
    wy = np.ones(side, dtype=np.float32)
    ramp = np.linspace(0.0, 1.0, m, dtype=np.float32)
    if hx0 > 0:
        wx[:m] = ramp
    if hx1 < w:
        wx[-m:] = ramp[::-1]
    if hy0 > 0:
        wy[:m] = ramp
    if hy1 < h:
        wy[-m:] = ramp[::-1]
    weight = wy[:, None] * wx[None, :]

    out = pb.copy()
    sub = out[hy0:hy1, hx0:hx1]
    out[hy0:hy1, hx0:hx1] = sub * (1.0 - weight) + np.minimum(sub, pb_head) * weight
    return out, (hx0, hy0, hx1, hy1)


def cutout_portrait_clean(im: Image.Image, comfy_dir: str = "") -> Image.Image:
    """Clean full-body standing/fighting portrait: exterior flood-fill, head 2-pass pocket removal, and halo defringing."""
    base = cutout_solid_bg(im, cut_bottom=True)
    rgb = np.asarray(base)[:, :, :3]
    alpha = np.asarray(base)[:, :, 3].astype(np.float32) / 255.0
    h, w = rgb.shape[:2]

    r, g, b = rgb[:, :, 0].astype(np.int16), rgb[:, :, 1].astype(np.int16), rgb[:, :, 2].astype(np.int16)
    mn = np.minimum(np.minimum(r, g), b)
    mx = np.maximum(np.maximum(r, g), b)
    lum = rgb.mean(axis=-1)
    is_bg_tone = ((mn >= 215) & ((mx - mn) <= 18) & ((r - b) <= 10)) | (
        (mn >= 198) & (lum >= 210) & (b >= r - 2) & ((b - r) <= 40)
    )

    biref_p, isnet_p = _resolve_rembg_models(comfy_dir)
    pb = pi = None
    head_box = None
    rgb_im = Image.fromarray(rgb, mode="RGB")
    if biref_p:
        try:
            pb = gmf.predict_fg_prob(rgb_im, biref_p, std_norm=True, use_sigmoid=True)
        except Exception:
            pb = None
    if isnet_p:
        try:
            pi = gmf.predict_fg_prob(rgb_im, isnet_p, std_norm=False, use_sigmoid=False)
        except Exception:
            pi = None

    # Restore interior white gear/boots mistakenly breached by RGB flood-fill when AI confidently predicts foreground
    if pb is not None:
        pi_ok = (pi >= 0.80) if pi is not None else False
        recover = (alpha <= 0.05) & ((pb >= 0.85) | ((pb >= 0.65) & pi_ok))
        recover[0, :] = recover[-1, :] = recover[:, 0] = recover[:, -1] = False
        if np.any(recover):
            alpha[recover] = np.clip((pb[recover] - 0.15) / 0.70, 0.0, 1.0)

    # 2nd-pass high-res crop on head/hair so tight enclosed background pockets inside curls/strands are resolved
    if biref_p and pb is not None and min(w, h) >= 384:
        pb, head_box = _refine_head_fg_prob(rgb_im, rgb, pb, biref_p)

    # Erase enclosed studio-white/cool pockets and non-white studio gradients where AI predicts background.
    # Never run AI-ignoring dark-ring removal on full-body portraits, or white boot toes/skirts/gloves get holed.
    if pb is not None and pi is not None:
        in_head = np.zeros((h, w), dtype=bool)
        if head_box:
            hx0, hy0, hx1, hy1 = head_box
            in_head[hy0:hy1, hx0:hx1] = True
        hair_bg = in_head & is_bg_tone & (pb < 0.48) & (pi < 0.88)
        grad_bg = (pb < 0.22) & (pi < 0.35)
        bg_ai = (alpha > 0.05) & ((is_bg_tone & (pb < 0.48) & (pi < 0.48)) | hair_bg | grad_bg)
        ncc, lbl, st, _ = cv2.connectedComponentsWithStats(bg_ai.astype(np.uint8), connectivity=8)
        for cid in range(1, ncc):
            if int(st[cid, cv2.CC_STAT_AREA]) >= 6:
                m = lbl == cid
                # Use pb directly for head pockets since ISNet misses tight gaps inside hair
                p_ref = np.where(in_head[m], pb[m], np.minimum(pb[m], pi[m]))
                alpha[m] = np.minimum(alpha[m], np.clip((p_ref - 0.30) / 0.18, 0.0, 1.0))
    elif (pb is not None) or (pi is not None):
        p_one = pb if pb is not None else pi
        bg_ai = is_bg_tone & (alpha > 0.05) & (p_one < 0.30)
        alpha[bg_ai] = 0.0

    rgba = np.dstack([rgb, np.clip(alpha * 255.0, 0, 255).astype(np.uint8)])
    return Image.fromarray(_defringe_white_rgba(rgba), mode="RGBA")


def cutout_solid_bg(im: Image.Image, cut_bottom: bool = True, neutral_floor: int = 218) -> Image.Image:
    """Flood-fill studio background connected to outer edges; disable cut_bottom for cropped bust portraits."""
    if im.mode == "RGBA" and np.any(np.asarray(im.getchannel("A")) < 250):
        return im.copy()
    rgb = np.asarray(im.convert("RGB"))
    h, w = rgb.shape[:2]
    r, g, b = rgb[:, :, 0].astype(np.int16), rgb[:, :, 1].astype(np.int16), rgb[:, :, 2].astype(np.int16)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    lum = rgb.mean(axis=-1)
    # Bright neutral studio white/light-grey or faint cool halo; warm pale skin at cropped edges stays safe with cut_bottom=False
    work = (((mn >= neutral_floor) & (mx - mn <= 16)) | ((mn >= 198) & (b >= r - 2) & (b - r <= 42) & (lum >= 220))).astype(np.uint8)
    ff = np.zeros((h + 2, w + 2), np.uint8)
    side_h = h if cut_bottom else int(h * 0.48)
    border_pts = (
        [(x, 0) for x in range(0, w, 2)]
        + [(0, y) for y in range(0, side_h, 2)]
        + [(w - 1, y) for y in range(0, side_h, 2)]
        + ([(x, h - 1) for x in range(0, w, 2)] if cut_bottom else [])
    )
    for sx, sy in border_pts:
        if work[sy, sx] == 1:
            cv2.floodFill(work, ff, (sx, sy), 2)
    ext = work == 2
    rgba = np.dstack([rgb, np.where(ext, 0, 255).astype(np.uint8)])
    return Image.fromarray(rgba, mode="RGBA")


_CHROMA_BG_PROMPTS = {
    "green": "simple background, solid background, no shadow, (green background:1.25), no background",
    "magenta": "simple background, solid background, no shadow, (magenta background:1.25), no background",
    "blue": "simple background, solid background, no shadow, (blue background:1.25), no background",
    "white": "simple background, white background",
}
_CHROMA_BG_NEGS = {
    "green": "white background, black background, grey background, gradient background, drop shadow, cast shadow, floor shadow, green outline, green tint",
    "magenta": "white background, black background, grey background, gradient background, drop shadow, cast shadow, floor shadow, magenta outline, pink tint",
    "blue": "white background, black background, grey background, gradient background, drop shadow, cast shadow, floor shadow, blue outline, blue tint",
    "white": "",
}
_CHROMA_BG_RGB = {
    "green": (0, 230, 0),
    "magenta": (235, 0, 235),
    "blue": (0, 90, 255),
}


def _choose_illust_chroma_bg(params: dict, parts_obj: dict, is_expr: bool = False) -> str:
    import generate_union_motion as gum
    manual = str(params.get("chroma_bg") or "auto").strip().lower()
    ns = type("P", (), {
        "chroma_bg": manual,
        "hair_prompt": parts_obj.get("hair", ""),
        "accent_color": parts_obj.get("top", ""),
        "shorts_color": parts_obj.get("bottom", ""),
        "glove_color": parts_obj.get("gloves", ""),
        "cuff_color": "",
        "boot_color": parts_obj.get("boots", ""),
        "eye_color": parts_obj.get("eyes", ""),
        "skirt_prompt": parts_obj.get("bottom", ""),
        "extra": f"{parts_obj.get('body_tags', '')} {parts_obj.get('extra', '')}",
    })()
    key = gum._pick_chroma_bg(ns)
    # Protect anime blush, lips, and pink tones on auto-mode expressions by preferring ToonOut on white.
    if is_expr and manual == "auto" and key == "magenta":
        return "white"
    return key


def _cutout_illust_chroma(
    im: Image.Image,
    key: str,
    comfy_dir: str = "",
    is_expr: bool = False,
    anchor_alpha: np.ndarray | None = None,
    expr_model: str | None = None,
) -> Image.Image:
    if key == "white":
        if is_expr:
            return cutout_expr_clean(im, expr_model, anchor_alpha=anchor_alpha)
        return cutout_portrait_clean(im, comfy_dir=comfy_dir)
    import generate_union_motion as gum
    rgb = np.asarray(im.convert("RGB"))
    corners = np.concatenate([
        rgb[:16, :16].reshape(-1, 3), rgb[:16, -16:].reshape(-1, 3),
        rgb[-16:, :16].reshape(-1, 3), rgb[-16:, -16:].reshape(-1, 3),
    ], axis=0)
    bg = np.median(corners, axis=0).astype(np.float32)
    if key == "green":
        bg_excess = float(bg[1] - max(bg[0], bg[2]))
    elif key == "blue":
        bg_excess = float(bg[2] - max(bg[0], bg[1]))
    else:
        bg_excess = float(min(bg[0], bg[2]) - bg[1])
    # Fallback to ToonOut when the model ignored the chroma key and drew a white/neutral backdrop.
    if bg_excess < 25.0:
        if is_expr:
            return cutout_expr_clean(im, expr_model, anchor_alpha=anchor_alpha)
        return cutout_portrait_clean(im, comfy_dir=comfy_dir)
    chroma_im = gum._cutout_chromakey_rgba(rgb, key)
    if is_expr and key == "magenta" and expr_model:
        try:
            pb = gmf.predict_fg_prob(im.convert("RGB"), expr_model, std_norm=True, use_sigmoid=True)
            rgba = np.asarray(chroma_im).copy()
            # Protect confident interior face/blush/lip pixels from magenta chroma bleed.
            protect = (pb > 0.80).astype(np.uint8)
            rgba[:, :, 3] = np.maximum(rgba[:, :, 3], protect * 255)
            chroma_im = Image.fromarray(rgba, mode="RGBA")
        except Exception:
            pass
    if is_expr and anchor_alpha is not None:
        ah, aw = anchor_alpha.shape[:2]
        rgba = np.asarray(chroma_im).copy()
        if rgba.shape[:2] == (ah, aw):
            clip = np.clip(anchor_alpha * 1.15, 0.0, 1.0)
            rgba[:, :, 3] = np.minimum(rgba[:, :, 3], (clip * 255.0).astype(np.uint8))
            chroma_im = Image.fromarray(rgba, mode="RGBA")
    return chroma_im


def ai_clean_portrait_file(png_path: str, comfy_dir: str = "", backup_path: str = "") -> str:
    """Cutout a standing or fighting-pose portrait PNG to transparent RGBA, backing up the original once."""
    if backup_path and not os.path.isfile(backup_path):
        os.makedirs(os.path.dirname(backup_path), exist_ok=True)
        shutil.copy2(png_path, backup_path)
    src_path = backup_path if (backup_path and os.path.isfile(backup_path)) else png_path
    with Image.open(src_path) as im:
        if im.mode == "RGBA":
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.getchannel("A"))
            src_im = bg
        else:
            src_im = im.convert("RGB")
        cleaned = cutout_portrait_clean(src_im, comfy_dir=comfy_dir)
    cleaned.save(png_path, "PNG")
    return png_path


def _whiten_studio_bg(im: Image.Image, comfy_dir: str = "") -> Image.Image:
    """Flatten border studio backdrops onto pure #FFFFFF, falling back to ONNX segmentation when mottled grey."""
    rgb_im = im.convert("RGB")
    arr = np.asarray(rgb_im)
    border = np.concatenate([arr[:12].reshape(-1, 3), arr[-12:].reshape(-1, 3), arr[:, :12].reshape(-1, 3), arr[:, -12:].reshape(-1, 3)], axis=0)
    if float(np.percentile(border.min(axis=1), 25)) < 225.0:
        biref, isnet = _resolve_rembg_models(comfy_dir)
        mdl = isnet or biref
        if mdl:
            is_biref = bool(biref and mdl == biref)
            prob = gmf.predict_fg_prob(rgb_im, mdl, std_norm=is_biref, use_sigmoid=is_biref)
            fg = np.clip((prob - 0.12) / 0.72, 0.0, 1.0)[:, :, None]
            out_arr = np.clip(arr.astype(np.float32) * fg + 255.0 * (1.0 - fg), 0.0, 255.0).astype(np.uint8)
            return Image.fromarray(out_arr, mode="RGB")
    cut = cutout_solid_bg(rgb_im, cut_bottom=True, neutral_floor=210)
    out = Image.new("RGB", cut.size, (255, 255, 255))
    out.paste(cut, mask=cut.getchannel("A"))
    return out


def project_illust_dirs(base_dir: str) -> dict[str, str]:
    """Return canonical `<base>/illust/{standing,fighting_pose,expressions}` subfolders."""
    illust_root = os.path.join(base_dir, "illust")
    return {
        "root": illust_root,
        "standing": os.path.join(illust_root, "standing"),
        "fighting": os.path.join(illust_root, "fighting_pose"),
        "expressions": os.path.join(illust_root, "expressions"),
    }


def resolve_standing_dir(project_dir: str) -> str:
    norm = os.path.normpath(project_dir)
    if os.path.basename(norm).lower() == "standing" and os.path.basename(os.path.dirname(norm)).lower() == "illust":
        return norm
    return project_illust_dirs(project_dir)["standing"]


def find_derived_file(base_dir: str, sid: str, filename: str = "") -> str:
    """Resolve derived/expression asset in `illust/...`, falling back to legacy `derived/` if present."""
    fn = filename or f"{sid}.png"
    dirs = project_illust_dirs(base_dir)
    target_dir = dirs["fighting"] if sid.startswith("fighting_pose") else dirs["expressions"]
    p_new = os.path.join(target_dir, fn)
    p_old = os.path.join(base_dir, "derived", fn)
    return p_new if (os.path.exists(p_new) or not os.path.exists(p_old)) else p_old


def assemble_expressions_sheet(derived_dir: str) -> str | None:
    """Pack up to 8 bust expression PNGs into a 1536x1024 (4x2) transparent RGBA sheet with uniform scale."""
    expr_slots = [s for s in DERIVED_SLOTS if s[2] == "expr"]
    cuts: list[tuple[int, Image.Image]] = []
    for i, (sid, _, _, _) in enumerate(expr_slots):
        p = os.path.join(derived_dir, f"{sid}.png")
        if not os.path.exists(p):
            continue
        with Image.open(p) as im:
            cut = cutout_solid_bg(im, cut_bottom=False)
        bbox = cut.getchannel("A").point(lambda v: 255 if v > 25 else 0).getbbox()
        if bbox:
            cut = cut.crop(bbox)
        cuts.append((i, cut))
    if not cuts:
        return None
    sheet = Image.new("RGBA", (1536, 1024), (0, 0, 0, 0))
    cell_w, cell_h = 384, 512
    # Equalize cropped heights to the shortest cut (clamped at 90% max) so crowns and bottom edges align uniformly
    max_h_raw = max(c.height for _, c in cuts)
    target_h = max(int(max_h_raw * 0.88), min(c.height for _, c in cuts))
    cuts = [(i, c.crop((0, 0, c.width, min(c.height, target_h)))) for i, c in cuts]
    max_w = max(c.width for _, c in cuts)
    scale = min((cell_w * 0.92) / float(max(1, max_w)), (cell_h * 0.94) / float(max(1, target_h)))
    for i, cut in cuts:
        tw, th = max(1, int(round(cut.width * scale))), max(1, int(round(cut.height * scale)))
        resized = cut.resize((tw, th), Image.Resampling.LANCZOS)
        cell = Image.new("RGBA", (cell_w, cell_h), (0, 0, 0, 0))
        cell.paste(resized, ((cell_w - tw) // 2, max(8, cell_h - th)), resized)
        sheet.paste(cell, ((i % 4) * cell_w, (i // 4) * cell_h), cell)
    out_sheet = os.path.join(derived_dir, "expressions_sheet.png")
    sheet.save(out_sheet, "PNG")
    return out_sheet


def _detect_face_box(rgb_np: np.ndarray) -> tuple[int, int, int, int] | None:
    """Locate upper-portrait core face skin bounding box (x0, y0, x1, y1), excluding hair highlights and neck/chest."""
    h, w = rgb_np.shape[:2]
    skin = _skin_pixel_mask(rgb_np)
    y_lo, y_hi = int(h * 0.14), int(h * 0.60)
    n_c, _, stats, centroids = cv2.connectedComponentsWithStats(skin[y_lo:y_hi, :].astype(np.uint8))
    best_box = None
    best_score = -1.0
    best_area = 0
    for ci in range(1, n_c):
        area = int(stats[ci, cv2.CC_STAT_AREA])
        cy_norm = (y_lo + centroids[ci][1]) / max(1, h)
        # Prefer the higher face component over neck/shoulder/chest blobs on topless or profile portraits.
        score = area / (1.0 + max(0.0, cy_norm - 0.36) * 5.0)
        if area >= 300 and score > best_score and 0.15 * w <= centroids[ci][0] <= 0.85 * w:
            best_score = score
            best_area = area
            bx, by, bw, bh = int(stats[ci, 0]), int(stats[ci, 1]), int(stats[ci, 2]), int(stats[ci, 3])
            best_box = (bx, y_lo + by, bx + bw, y_lo + by + bh)
    if best_box and best_area >= 300:
        return best_box
    sy, sx = np.where(skin[y_lo:y_hi, :])
    if len(sx) < 200:
        return None
    return (
        int(np.percentile(sx, 10)),
        y_lo + int(np.percentile(sy, 10)),
        int(np.percentile(sx, 90)),
        y_lo + int(np.percentile(sy, 90)),
    )


def load_expr_alpha(path: str) -> np.ndarray | None:
    """Return normalized [0, 1] alpha array from an existing RGBA expression PNG, or None if opaque/missing."""
    if not os.path.isfile(path):
        return None
    with Image.open(path) as im_a:
        if im_a.mode == "RGBA" and np.any(np.asarray(im_a.getchannel("A")) < 250):
            return np.asarray(im_a.getchannel("A")).astype(np.float32) / 255.0
    return None


def cutout_expr_clean(
    im: Image.Image,
    model_path: str | None = None,
    anchor_alpha: np.ndarray | None = None,
) -> Image.Image:
    """Clean bust portrait via BiRefNet-ToonOut + isnet-anime consensus, or inherit 01_neutral's alpha silhouette."""
    if not model_path and anchor_alpha is None:
        return cutout_solid_bg(im, cut_bottom=False)

    if im.mode == "RGBA" and np.any(np.asarray(im.getchannel("A")) < 250):
        bg_w = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg_w.alpha_composite(im)
        rgb_im = bg_w.convert("RGB")
        prior_alpha = np.asarray(im.getchannel("A"))
    else:
        rgb_im = im.convert("RGB")
        prior_alpha = None

    rgb = np.asarray(rgb_im)
    h, w = rgb.shape[:2]
    r, g, b = rgb[:, :, 0].astype(np.int16), rgb[:, :, 1].astype(np.int16), rgb[:, :, 2].astype(np.int16)
    mn = np.minimum(np.minimum(r, g), b)
    mx = np.maximum(np.maximum(r, g), b)
    lum = rgb.mean(axis=-1)

    # Never treat warm peach/skin highlights (r - b > 8) as studio white unless BiRefNet marks it low-fg cream background
    is_neutral_white = (mn >= 216) & ((mx - mn) <= 14) & ((r - b) <= 8)
    is_cream_bg = (mn >= 216) & ((mx - mn) <= 28) & ((r - b) <= 24)
    is_cool_bg = (mn >= 172) & (lum >= 188) & (b >= r - 2) & ((b - r) <= 52)
    is_studio_white = is_neutral_white | is_cool_bg

    fbox = _detect_face_box(rgb)
    fmask = np.zeros((h, w), dtype=np.uint8)
    if fbox:
        fx0, fy0, fx1, fy1 = fbox
        cv2.ellipse(
            fmask,
            ((fx0 + fx1) // 2, (fy0 + fy1) // 2),
            (max(16, int((fx1 - fx0) * 0.62)), max(16, int((fy1 - fy0) * 0.62))),
            0, 0, 360, 1, -1,
        )

    if anchor_alpha is not None:
        alpha = (
            cv2.resize(anchor_alpha.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            if anchor_alpha.shape[:2] != (h, w)
            else anchor_alpha.astype(np.float32).copy()
        )
        # Trim outer-edge neutral/cream background clouds if 02..08 shifted jaw/hair slightly inside the inherited 01_neutral alpha
        edge_air = cv2.dilate((alpha < 0.25).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        alpha[edge_air & (is_neutral_white | is_cream_bg) & (fmask == 0)] = 0.0
    else:
        is_biref = "birefnet" in os.path.basename(model_path).lower()
        isnet_path = gmf.resolve_sibling_onnx(model_path, "isnet-anime.onnx")

        prob_full = None
        try:
            prob_full = gmf.predict_fg_prob(rgb_im, model_path, std_norm=is_biref, use_sigmoid=is_biref)
        except Exception:
            # Fallback to lighter isnet-anime if BiRefNet hits host memory pressure
            if is_biref and isnet_path:
                prob_full = gmf.predict_fg_prob(rgb_im, isnet_path, std_norm=False, use_sigmoid=False)
                is_biref = False
            else:
                return cutout_solid_bg(im, cut_bottom=False)

        # Never erase dark outlines, dark skin shadows, or colored hair/clothes; allow low-fg pale cream backgrounds through
        is_light_bg = is_studio_white | (is_cream_bg & (prob_full < 0.35))
        alpha = np.where(is_light_bg, np.clip((prob_full - 0.15) / 0.70, 0.0, 1.0), 1.0).astype(np.float32)
        isnet_prob = prob_full
        if is_biref and isnet_path:
            # Restrict isnet-anime intersection to near-neutral/cream studio bg so cool-shaded white tops and silver hair stay intact.
            pure_white = (mn >= 220) & ((mx - mn) <= 26) & ((r - b) <= 22)
            isnet_prob = gmf.predict_fg_prob(rgb_im, isnet_path, std_norm=False, use_sigmoid=False)
            alpha = np.where(
                pure_white & (isnet_prob < 0.25),
                np.minimum(alpha, np.clip((isnet_prob - 0.06) / 0.16, 0.0, 1.0)),
                alpha,
            )
            # Protect confident ISNet specular glints dropped by BiRefNet, but never override confident ToonOut neutral-white background
            isnet_keep = (isnet_prob >= 0.75) & (~is_neutral_white | ((isnet_prob >= 0.90) & (prob_full >= 0.20)))
            alpha = np.where(isnet_keep, np.maximum(alpha, np.clip((isnet_prob - 0.65) / 0.25, 0.0, 1.0)), alpha)
        if prior_alpha is not None:
            alpha = np.minimum(alpha, prior_alpha.astype(np.float32) / 255.0)

        # Flood-fill upper/exterior studio background; extend full side height for pure neutral white so lower hair gaps never stick
        fg_guard = (isnet_prob >= 0.80) if (is_biref and isnet_path) else np.zeros_like(fmask, dtype=bool)
        work = (((is_studio_white | is_cream_bg) & (~fg_guard) & ((fmask == 0) | (prob_full < 0.35)) & (prob_full < 0.78)) | (alpha < 0.08)).astype(np.uint8)
        ff = np.zeros((h + 2, w + 2), np.uint8)
        side_lim = int(h * 0.48)
        seeds = [(x, 0) for x in range(0, w, 2)] + [(0, y) for y in range(0, side_lim, 2)] + [(w - 1, y) for y in range(0, side_lim, 2)]
        for sx, sy in seeds:
            if work[sy, sx] == 1:
                cv2.floodFill(work, ff, (sx, sy), 2)
        work_neutral = (
            (
                is_neutral_white
                & ((mx - mn) <= 12)
                & ((r - b) <= 6)
                & (fmask == 0)
                & (~fg_guard)
                & ((prob_full < 0.995) | ((mn >= 240) & (isnet_prob < 0.55)))
            )
            | (work == 2)
        ).astype(np.uint8)
        ff_n = np.zeros((h + 2, w + 2), np.uint8)
        wing_seeds = (
            [(0, y) for y in range(side_lim, h, 2)]
            + [(w - 1, y) for y in range(side_lim, h, 2)]
            + [(x, h - 1) for x in range(0, int(w * 0.22), 2)]
            + [(x, h - 1) for x in range(int(w * 0.78), w, 2)]
        )
        for sx, sy in wing_seeds:
            if work_neutral[sy, sx] == 1:
                cv2.floodFill(work_neutral, ff_n, (sx, sy), 2)
        alpha[(work == 2) | (work_neutral == 2)] = 0.0

        # Protect small isolated specular dots (<= 350px) inside solid dark fabric, never low-prob studio white holes
        hn, hlbl, hst, _ = cv2.connectedComponentsWithStats((alpha < 0.5).astype(np.uint8), connectivity=8)
        for hid in range(1, hn):
            hx, hy, hbw, hbh = hst[hid, :4]
            if int(hst[hid, cv2.CC_STAT_AREA]) <= 350 and hx > 2 and hy > 2 and hx + hbw < w - 2 and hy + hbh < h - 2:
                hm = hlbl == hid
                if not np.all((is_neutral_white[hm] | is_cool_bg[hm]) & (prob_full[hm] < 0.45) & (isnet_prob[hm] < 0.45)):
                    alpha[hm] = 1.0

        # Remove enclosed neutral/cool pockets trapped inside dark hair locks or outer hair/arm corners
        gmf.erase_enclosed_hair_pockets(
            rgb, alpha, fmask=fmask, isnet_prob=isnet_prob, toon_prob=prob_full, check_outer_corners=True, min_pure_area=120,
        )

    # Keep detected face skin/features opaque without ever painting exterior studio-white/cream background back to alpha=1
    if anchor_alpha is None:
        alpha[(fmask > 0) & (work != 2) & ((~(is_studio_white | is_cream_bg)) | (prob_full >= 0.45))] = 1.0
    else:
        alpha[(fmask > 0) & (~(is_neutral_white | is_cream_bg))] = 1.0

    rgba = np.dstack([rgb, np.clip(alpha * 255.0, 0, 255).astype(np.uint8)])
    return Image.fromarray(_defringe_white_rgba(rgba), mode="RGBA")


def ai_clean_expr_file(
    out_path: str,
    model_path: str,
    backup_path: str = "",
    anchor_alpha: np.ndarray | None = None,
):
    """Backup pre-AI expression PNG once and apply BiRefNet-ToonOut (or inherited 01_neutral alpha) cutout."""
    if backup_path and not os.path.exists(backup_path):
        os.makedirs(os.path.dirname(backup_path), exist_ok=True)
        shutil.copy2(out_path, backup_path)
    src_path = backup_path if (backup_path and os.path.exists(backup_path)) else out_path
    with Image.open(src_path) as im:
        cutout_expr_clean(im, model_path, anchor_alpha=anchor_alpha).save(out_path, "PNG")


ENGINE_PRESETS = {
    "wai17": {
        "ckpt": "waiIllustriousSDXL_v170.safetensors",
        "lora_illust": r"bloomblow\bloomblow_illust_wai17_v1.safetensors",
        "lora_motion": r"bloomblow\bloomblow_motion_wai17_v1.safetensors",
        "ip_file": "ip_adapter_Noobtest_800000.bin",
        "cfg": 5.5,
        "stand_lora": 0.80,
        "fight_lora": 0.80,
        "expr_lora": 0.80,
        "no_glow_neg": "",
    },
}


def resolve_engine(engine: str = "") -> tuple[str, dict]:
    key = (engine or "wai17").strip().lower()
    if key not in ENGINE_PRESETS:
        key = "wai17"
    return key, ENGINE_PRESETS[key]


def exec_illust_comfy(
    pos: str,
    neg: str,
    seed: int,
    steps: int,
    cfg: float,
    lora_str: float,
    comfy_dir: str,
    ref_fn: str = "",
    ip_weight: float = 0.60,
    ip_end: float = 1.0,
    ip_weight_type: str = "linear",
    face_ref_fn: str = "",
    face_ip_weight: float = 0.0,
    face_ip_end: float = 0.72,
    face_weight_type: str = "linear",
    init_fn: str = "",
    mask_fn: str = "",
    canny_fn: str = "",
    canny_strength: float = 0.45,
    canny_end: float = 0.70,
    denoise: float = 1.0,
    prefix: str = "BloomBlowStudio/illust",
    is_cancelled=None,
    engine: str = "wai17",
) -> str | None:
    """Execute ComfyUI SDXL illustration workflow (optional img2img/inpaint, canny, and IP-Adapter)."""
    gmf.sync_program_loras(comfy_dir)
    _, eng = resolve_engine(engine)
    if eng["no_glow_neg"] and "halo" not in neg.lower():
        neg = f"{neg}, {eng['no_glow_neg']}" if neg else eng["no_glow_neg"]
    wf = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": eng["ckpt"]}},
        "2": {"class_type": "LoraLoader", "inputs": {"model": ["1", 0], "clip": ["1", 1], "lora_name": eng["lora_illust"], "strength_model": lora_str, "strength_clip": lora_str}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 1], "text": pos}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 1], "text": neg}},
        "6": {"class_type": "KSampler", "inputs": {"model": ["2", 0], "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "euler_ancestral", "scheduler": "normal", "positive": ["3", 0], "negative": ["4", 0], "latent_image": ["5", 0], "denoise": denoise}},
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
        "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": f"{prefix}_{seed}"}},
    }
    if init_fn:
        wf["10"] = {"class_type": "LoadImage", "inputs": {"image": init_fn}}
        if mask_fn:
            wf["9"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["10", 0], "vae": ["1", 2]}}
            wf["11"] = {"class_type": "LoadImage", "inputs": {"image": mask_fn}}
            wf["15"] = {"class_type": "ImageToMask", "inputs": {"image": ["11", 0], "channel": "red"}}
            wf["5"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["9", 0], "mask": ["15", 0]}}
        else:
            wf["5"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["10", 0], "vae": ["1", 2]}}
    else:
        wf["5"] = {"class_type": "EmptyLatentImage", "inputs": {"width": 768, "height": 1024, "batch_size": 1}}
    if canny_fn:
        wf["12"] = {"class_type": "ControlNetLoader", "inputs": {"control_net_name": "controlnet-canny-sdxl-1.0.safetensors"}}
        wf["13"] = {"class_type": "LoadImage", "inputs": {"image": canny_fn}}
        wf["14"] = {"class_type": "ControlNetApplyAdvanced", "inputs": {"positive": ["3", 0], "negative": ["4", 0], "control_net": ["12", 0], "image": ["13", 0], "strength": canny_strength, "start_percent": 0.0, "end_percent": canny_end}}
        wf["6"]["inputs"]["positive"] = ["14", 0]
        wf["6"]["inputs"]["negative"] = ["14", 1]
    if (ref_fn and ip_weight > 0) or (face_ref_fn and face_ip_weight > 0):
        wf["20"] = {"class_type": "IPAdapterModelLoader", "inputs": {"ipadapter_file": eng["ip_file"]}}
        wf["21"] = {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"}}
        ip_out = "2"
        if ref_fn and ip_weight > 0:
            wf["22"] = {"class_type": "LoadImage", "inputs": {"image": ref_fn}}
            wf["23"] = {"class_type": "IPAdapterAdvanced", "inputs": {
                "model": [ip_out, 0], "ipadapter": ["20", 0], "image": ["22", 0], "clip_vision": ["21", 0],
                "weight": ip_weight, "weight_type": ip_weight_type, "combine_embeds": "concat",
                "start_at": 0.0, "end_at": ip_end, "embeds_scaling": "V only",
            }}
            ip_out = "23"
        if face_ref_fn and face_ip_weight > 0:
            wf["24"] = {"class_type": "LoadImage", "inputs": {"image": face_ref_fn}}
            wf["25"] = {"class_type": "IPAdapterAdvanced", "inputs": {
                "model": [ip_out, 0], "ipadapter": ["20", 0], "image": ["24", 0], "clip_vision": ["21", 0],
                "weight": face_ip_weight, "weight_type": face_weight_type, "combine_embeds": "concat",
                "start_at": 0.0, "end_at": face_ip_end, "embeds_scaling": "V only",
            }}
            ip_out = "25"
        wf["6"]["inputs"]["model"] = [ip_out, 0]

    return _submit_comfy_and_wait(wf, "8", "일러스트 생성 시간 초과", is_cancelled=is_cancelled)


def _submit_comfy_and_wait(wf: dict, output_key: str, timeout_msg: str, is_cancelled=None) -> str | None:
    payload = json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode("utf-8")
    pid = json.loads(
        urllib.request.urlopen(
            urllib.request.Request(f"{gmf.COMFY_URL}/prompt", data=payload, headers={"Content-Type": "application/json"}),
            timeout=30,
        ).read()
    )["prompt_id"]
    for _ in range(180):
        if is_cancelled and is_cancelled():
            return None
        time.sleep(1.5)
        h = gmf.comfy_history(pid)
        if pid in h:
            item = h[pid]
            if item["status"]["status_str"] != "success":
                raise RuntimeError(f"ComfyUI 오류: {item['status']}")
            img = item["outputs"][output_key]["images"][0]
            return os.path.join(gmf.COMFY_OUTPUT, img.get("subfolder", ""), img["filename"])
    raise TimeoutError(timeout_msg)


def _clean_bg_suffix(suffix: str) -> str:
    """Keep clean unweighted background tags; negative guards suppress dark/grey backdrops without CFG blowout."""
    return (suffix or "").strip()


def run_standing(
    project_dir: str,
    params: dict,
    comfy_dir: str,
    log=None,
    is_cancelled=None,
) -> str | None:
    """Generate a standalone full-body standing illustration + prompt metadata sidecar."""
    stand_dir = resolve_standing_dir(project_dir)
    os.makedirs(stand_dir, exist_ok=True)
    seed = int(params.get("seed", 42))
    engine_key, eng = resolve_engine(params.get("engine", "wai17"))
    steps = int(params.get("steps", 26))
    raw_cfg = params.get("cfg")
    cfg = float(raw_cfg if raw_cfg not in (None, "") else eng["cfg"])
    raw_lora = params.get("lora_strength")
    lora_str = float(raw_lora if raw_lora not in (None, "") else eng["stand_lora"])
    parts_obj = parse_custom_parts(params.get("custom_prompt", ""), params.get("custom_parts"))
    body_type = normalize_body_type(params.get("body_type") or parts_obj.get("body"))
    parts_obj["body"] = body_type
    custom_str = join_custom_parts(parts_obj, include_lower=True) or params.get("custom_prompt", "").strip()
    stand_body_str = join_custom_parts(parts_obj, include_lower=True, emphasize_parts=False) or custom_str
    rule_pos, rule_neg = apply_preset_rules(parts_obj)
    bg_key = _choose_illust_chroma_bg(params, parts_obj, is_expr=False)
    bg_suffix = _CHROMA_BG_PROMPTS[bg_key]
    pos = dedupe_prompt_tags(
        params.get("base_prefix", "").strip(),
        stand_body_str,
        rule_pos,
        bg_suffix,
    ) or params.get("prompt", "").strip()
    assert pos, "프롬프트가 비어 있습니다."
    chroma_neg = _CHROMA_BG_NEGS.get(bg_key, "")
    neg = dedupe_prompt_tags(
        _illust_consistency_negs(parts_obj, stand_body_str, include_lower=True),
        params.get("negative", "").strip(),
        "punching, throwing punch, extended arm, lunging, crouching, hunched",
        chroma_neg,
        rule_neg,
    )
    out_name = params.get("filename", "").strip() or f"standing_seed{seed}.png"
    if not out_name.lower().endswith(".png"):
        out_name += ".png"
    dst = os.path.join(stand_dir, os.path.basename(out_name))

    if log:
        log(f"워크플로우 1 실행: 일러스트 생성 중 (engine={engine_key}, chroma={bg_key}, cfg={cfg}, lora={lora_str:.2f}, seed={seed})...")
    src = exec_illust_comfy(
        pos, neg, seed, steps, cfg, lora_str, comfy_dir,
        prefix="BloomBlowAutoTmp/illust", is_cancelled=is_cancelled,
        engine=engine_key,
    )
    if src is None:
        if log:
            log("일러스트 생성이 사용자에 의해 중지됨")
        return None
    with Image.open(src) as im_s:
        _cutout_illust_chroma(im_s, bg_key, comfy_dir=comfy_dir, is_expr=False).save(dst, "PNG")
    with open(dst + ".json", "w", encoding="utf-8") as mf:
        json.dump(
            {"custom_prompt": custom_str, "custom_parts": parts_obj, "body_type": body_type, "seed": seed},
            mf, ensure_ascii=False, indent=2,
        )
    if log:
        log(f"일러스트 완료: {dst}")
    return dst


def run_derived(
    base_dir: str,
    params: dict,
    comfy_dir: str,
    log=None,
    set_total=None,
    set_progress=None,
    set_current=None,
    set_last_output=None,
    is_cancelled=None,
    recover_comfy=None,
) -> str | None:
    """Generate fighting-pose candidate(s) and/or 8 anchored bust expression portraits + sheet."""
    dirs = project_illust_dirs(base_dir)
    fight_dir = dirs["fighting"]
    expr_dir = dirs["expressions"]

    ref_image = params.get("ref_image", "").strip()
    assert ref_image and os.path.exists(ref_image), f"기준 스탠딩 일러스트가 없습니다: {ref_image}"
    ref_fn = "bbstudio_derived_ref.png"

    # Crop head & chest via foreground bbox so sports bra/topless upper chest transfers without waist/shorts
    face_ref_fn = "bbstudio_derived_face_ref.png"
    expr_face_ref_fn = "bbstudio_derived_bust_ref.png"
    fight_gear_ref_fn = "bbstudio_derived_fight_gear_ref.png"
    fight_ref_fn = ref_fn
    with Image.open(ref_image) as im_r:
        # Composite transparent RGBA standing refs onto pure #FFFFFF for IP-Adapter while keeping the exact alpha mask.
        if im_r.mode == "RGBA":
            cut_r = im_r.convert("RGBA")
            white_r = Image.new("RGB", cut_r.size, (255, 255, 255))
            white_r.paste(cut_r, mask=cut_r.getchannel("A"))
        else:
            white_r = _whiten_studio_bg(im_r, comfy_dir)
            cut_r = cutout_solid_bg(white_r)
        white_r.save(os.path.join(gmf.COMFY_INPUT, ref_fn))
        ref_skin_lab = _measure_skin_lab(cut_r)
        bx0, by0, bx1, by1 = cut_r.getchannel("A").point(lambda v: 255 if v > 25 else 0).getbbox() or (0, 0, white_r.width, white_r.height)
        crop_box = (
            max(0, bx0 - 24),
            max(0, by0 - 20),
            min(white_r.width, bx1 + 24),
            min(white_r.height, by0 + int((by1 - by0) * 0.24)),
        )
        face_img = white_r.crop(crop_box)
        bust_box = (
            max(0, bx0 - 24),
            max(0, by0 - 20),
            min(white_r.width, bx1 + 24),
            min(white_r.height, by0 + int((by1 - by0) * 0.38)),
        )
        bust_img = white_r.crop(bust_box)
        bust_cut = cut_r.crop(bust_box)
        fight_img = white_r
        if _head_facing_delta(np.asarray(bust_cut.convert("RGB")), np.asarray(bust_cut.getchannel("A")) > 25) < -0.01:
            face_img = face_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            bust_img = bust_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            fight_ref_fn = "bbstudio_derived_fight_ref_r.png"
            fight_img = white_r.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            fight_img.save(os.path.join(gmf.COMFY_INPUT, fight_ref_fn))
        face_img.save(os.path.join(gmf.COMFY_INPUT, face_ref_fn))
        bust_img.save(os.path.join(gmf.COMFY_INPUT, expr_face_ref_fn))
        # Build 2x2 head/prop/gear collage from standing so cuffs, waistband, boots, and ribbons stay consistent
        fbx0, fby0, fbx1, fby1 = (
            (white_r.width - bx1, by0, white_r.width - bx0, by1)
            if fight_img is not white_r
            else (bx0, by0, bx1, by1)
        )
        fbw, fbh = max(1, fbx1 - fbx0), max(1, fby1 - fby0)
        gear_col = Image.new("RGB", (768, 768), (255, 255, 255))
        for gi_idx, (ry0, ry1) in enumerate(((0.0, 0.28), (0.18, 0.48), (0.36, 0.62), (0.68, 1.00))):
            px0 = max(0, fbx0 - 20)
            px1 = min(fight_img.width, fbx1 + 20)
            py0 = max(0, fby0 + int(fbh * ry0))
            py1 = min(fight_img.height, fby0 + int(fbh * ry1))
            patch = fight_img.crop((px0, py0, px1, max(py0 + 1, py1)))
            patch.thumbnail((368, 368), Image.Resampling.LANCZOS)
            gr, gc = divmod(gi_idx, 2)
            gear_col.paste(patch, (gc * 384 + (384 - patch.width) // 2, gr * 384 + (384 - patch.height) // 2))
        gear_col.save(os.path.join(gmf.COMFY_INPUT, fight_gear_ref_fn))

    raw_parts = params.get("custom_parts")
    custom = params.get("custom_prompt", "").strip()
    rj = {}
    if os.path.isfile(ref_image + ".json"):
        try:
            with open(ref_image + ".json", "r", encoding="utf-8") as rjf:
                rj = json.load(rjf)
        except Exception:
            pass
    if not raw_parts and not custom and rj:
        raw_parts = rj.get("custom_parts")
        custom = (rj.get("custom_prompt") or "").strip()
    parts_obj = parse_custom_parts(custom, raw_parts)
    body_type = normalize_body_type(params.get("body_type") or parts_obj.get("body"))
    parts_obj["body"] = body_type
    custom = join_custom_parts(parts_obj, include_lower=True) or custom
    suffix = _clean_bg_suffix(params.get("base_suffix", "simple background, white background"))
    neg = params.get("negative", "").strip() or DEFAULT_ILL_NEG
    ref_seed = _read_ref_seed(ref_image, rj)
    raw_seed = params.get("seed")
    if raw_seed in (None, ""):
        raw_seed = ref_seed
    seed_base = int(raw_seed if raw_seed not in (None, "") else 1000)
    engine_key, eng = resolve_engine(params.get("engine", "wai17"))
    steps = int(params.get("steps", 26))
    raw_cfg = params.get("cfg")
    cfg = float(raw_cfg if raw_cfg not in (None, "") else eng["cfg"])
    raw_lora = params.get("lora_strength")
    lora_str = float(raw_lora if raw_lora not in (None, "") else eng["fight_lora"])
    ip_weight = float(params.get("ip_weight", 0.60))
    skip_existing = bool(params.get("skip_existing", False))
    override_tag = params.get("slot_prompt", "").strip()
    raw_slot_prompts = params.get("slot_prompts")
    slot_prompts_map = raw_slot_prompts if isinstance(raw_slot_prompts, dict) else {}

    req_slots = params.get("slots") or ["all"]
    slot_map = {s[0]: s for s in DERIVED_SLOTS}
    if req_slots == ["all"]:
        targets = DERIVED_SLOTS
    elif req_slots == ["expr_all"]:
        targets = [s for s in DERIVED_SLOTS if s[2] == "expr"]
    else:
        targets = [slot_map[k] for k in req_slots if k in slot_map]

    if any(s[2] == "fighting" for s in targets):
        os.makedirs(fight_dir, exist_ok=True)
    if any(s[2] == "expr" for s in targets):
        os.makedirs(expr_dir, exist_ok=True)

    if set_total:
        set_total(len(targets))
    if set_progress:
        set_progress(0)

    neutral_path = find_derived_file(base_dir, "01_neutral")
    neutral_init_fn = ""
    neutral_mask_fn = ""
    neutral_canny_fn = ""
    fight_bg_key = _choose_illust_chroma_bg(params, parts_obj, is_expr=False)
    expr_bg_key = _choose_illust_chroma_bg(params, parts_obj, is_expr=True)
    init_bg_rgb = _CHROMA_BG_RGB.get(expr_bg_key, (255, 255, 255))

    def _prep_neutral_anchor():
        nonlocal neutral_init_fn, neutral_mask_fn, neutral_canny_fn, neutral_path
        neutral_path = find_derived_file(base_dir, "01_neutral")
        if not os.path.exists(neutral_path):
            return
        neutral_init_fn = "bbstudio_derived_neutral_init.png"
        neutral_mask_fn = "bbstudio_derived_neutral_mask.png"
        neutral_canny_fn = "bbstudio_derived_neutral_canny.png"
        with Image.open(neutral_path) as im_n:
            if im_n.mode == "RGBA":
                bg = Image.new("RGB", im_n.size, init_bg_rgb)
                bg.paste(im_n, mask=im_n.getchannel("A"))
            else:
                bg = im_n.convert("RGB")
            bg.save(os.path.join(gmf.COMFY_INPUT, neutral_init_fn))
            gray = cv2.cvtColor(np.asarray(bg), cv2.COLOR_RGB2GRAY)
        eh, ew = gray.shape
        edges = cv2.Canny(gray, 80, 180)
        fbox = _detect_face_box(np.asarray(bg))
        if fbox:
            fx0, fy0, fx1, fy1 = fbox
            cx = (fx0 + fx1) // 2
            cy = fy0 + int((fy1 - fy0) * 0.42)
            rx = min(int(ew * 0.22), max(int(ew * 0.16), int((fx1 - fx0) * 0.56)))
            ry = min(int(eh * 0.18), max(int(eh * 0.14), int((fy1 - fy0) * 0.62)))
        else:
            cx, cy, rx, ry = int(ew * 0.50), int(eh * 0.42), int(ew * 0.20), int(eh * 0.15)
        fmask = np.zeros((eh, ew), dtype=np.uint8)
        cv2.ellipse(fmask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
        edges[fmask > 20] = 0
        Image.fromarray(np.stack([edges] * 3, axis=-1)).save(os.path.join(gmf.COMFY_INPUT, neutral_canny_fn))
        fmask = cv2.GaussianBlur(fmask, (31, 31), 0)
        Image.fromarray(fmask, mode="L").save(os.path.join(gmf.COMFY_INPUT, neutral_mask_fn))

    if any(s[2] == "expr" for s in targets):
        _prep_neutral_anchor()

    expr_model = gmf.ensure_birefnet_toonout_model(comfy_dir, log=log, is_cancelled=is_cancelled) if any(s[2] == "expr" for s in targets) else None
    if expr_model:
        gmf.ensure_isnet_anime_model(comfy_dir, log=log, is_cancelled=is_cancelled)
    neutral_alpha = load_expr_alpha(neutral_path)
    last_out = None
    for idx, (sid, label, kind, default_tag) in enumerate(targets, 1):
        if is_cancelled and is_cancelled():
            if log:
                log(f"파생 생성 중지됨 ({idx - 1}/{len(targets)})")
            break
        out_dir = fight_dir if kind == "fighting" else expr_dir
        dst = os.path.join(out_dir, f"{sid}.png")
        if set_current:
            set_current(sid)
        if skip_existing and os.path.exists(dst):
            if set_progress:
                set_progress(idx)
            if log:
                log(f"[{idx}/{len(targets)}] 스킵: {sid}")
            continue
        mapped_tag = str(slot_prompts_map.get(sid) or "").strip()
        tag = (override_tag if (len(targets) == 1 and override_tag) else mapped_tag) or default_tag
        init_fn, mask_fn, canny_fn, denoise, use_ip = "", "", "", 1.0, ip_weight
        use_wt, use_face_ref, use_face_ip = "linear", "", 0.0
        use_canny_str, use_canny_end = 0.45, 0.70
        fight_rules_pos, fight_rules_neg = apply_preset_rules({"_fight_pose": tag})
        common_pre = (params.get("base_prefix") or "bloomblow_illust, 1girl, female boxer").strip()
        rule_pos, rule_neg = apply_preset_rules(parts_obj)
        if kind == "fighting" and fight_rules_pos:
            rule_pos = ", ".join(filter(None, [rule_pos, fight_rules_pos]))
        if kind == "fighting" and fight_rules_neg:
            rule_neg = ", ".join(filter(None, [rule_neg, fight_rules_neg]))
        def _exec_slot(**kw):
            kw.setdefault("engine", engine_key)
            try:
                return exec_illust_comfy(**kw)
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
                if recover_comfy and recover_comfy(exc):
                    return exec_illust_comfy(**kw)
                raise

        expr_pose = (
            params.get("expr_pose_prefix")
            or "solo, center composition, (upper body:1.10), bust shot, portrait, slight three-quarter view, facing slightly right, looking ahead, both eyes visible"
        ).strip()
        use_face_end = 0.72
        use_face_wt = "linear"
        if kind == "fighting":
            preset_id = (params.get("fight_pose_preset") or "high_guard").strip()
            preset_cfg = FIGHT_POSE_PRESETS.get(preset_id, {})
            pose_only = tag.strip() or preset_cfg.get("pos", FIGHT_POSE_PRESETS["high_guard"]["pos"])
            if preset_id == "high_guard" and pose_only == "fighting_pose, fighting stance, facing right, looking ahead, focused gaze":
                pose_only = FIGHT_POSE_PRESETS["high_guard"]["pos"]
            pl_low = pose_only.lower()
            if "fullbody_standing" in pl_low:
                lead_str = pose_only
            else:
                lead_parts = ["(full body:1.25)"] if "full body" not in pl_low else []
                if "fighting_pose" not in pl_low:
                    lead_parts.extend(["fighting_pose", "fighting stance"])
                if "facing" not in pl_low and "looking" not in pl_low:
                    lead_parts.extend(["facing right", "looking ahead"])
                lead_parts.append(pose_only)
                lead_str = ", ".join(lead_parts)
            fight_custom = join_custom_parts(parts_obj, include_lower=True, emphasize_parts=False, garments_first=False, balanced=True) or custom
            fight_bg_suffix = _CHROMA_BG_PROMPTS[fight_bg_key]
            pos = dedupe_prompt_tags(common_pre, lead_str, fight_custom, rule_pos, fight_bg_suffix)
            preset_neg = preset_cfg.get("neg", "")
            use_neg = dedupe_prompt_tags(
                _illust_consistency_negs(parts_obj, fight_custom, include_lower=True),
                neg,
                "" if "looking at viewer" in pl_low else "looking at viewer, eye contact",
                "cropped, out of frame",
                _CHROMA_BG_NEGS.get(fight_bg_key, ""),
                rule_neg,
                preset_neg,
            )
            use_ref = fight_ref_fn
            use_lora = lora_str
            # Respect caller lora_str & ip_weight without silent overrides/clamping.
            use_ip = ip_weight
            use_end = 0.70
            use_wt = "style transfer"
            use_face_ref = ""
            use_face_ip = 0.0
            use_face_end = 0.70
            use_face_wt = "style transfer"
        else:
            # WAI v170: keep full user character parts (esp. glove colors) and let `upper body` prompt frame cleanly.
            expr_custom = join_custom_parts(parts_obj, include_lower=True)
            expr_bg_suffix = _CHROMA_BG_PROMPTS[expr_bg_key]
            pos = dedupe_prompt_tags(common_pre, expr_pose, expr_custom, rule_pos, tag, expr_bg_suffix)
            slot_negs = []
            if sid in ("07_hit", "08_joy"):
                slot_negs.append("(open eyes:1.30), wide-eyed, pupils, iris")
            if sid == "02_talk":
                slot_negs.append("(closed mouth:1.35), sealed lips, silent, surprised, shocked, startled, timid, worried, embarrassed, blush")
            elif sid == "07_hit":
                slot_negs.append("smile, happy, calm expression, relaxed face, head tilted back, tilted head, looking up")
            elif sid == "03_angry":
                slot_negs.append("smile, happy, gentle smile, open mouth, sad, worried, droopy eyes, half-closed eyes, shadow over eyes, gloomy, dark shadow on face")
            elif sid == "05_flat":
                slot_negs.append("smile, happy, angry, glaring, furrowed brows, scowl, frown, sweat, half-closed eyes, sleepy")
            facing_neg = "(profile:1.40), (side profile:1.40), (side view:1.40), from side, facing sideways, turned away, (facing left:1.35), looking left, cropped chest, edge of frame"
            use_neg = dedupe_prompt_tags(
                _illust_consistency_negs(parts_obj, expr_custom, include_lower=True),
                neg,
                *slot_negs,
                facing_neg,
                _CHROMA_BG_NEGS.get(expr_bg_key, ""),
                rule_neg,
                "drop shadow, background shadow, multiple views, multiple panels, split screen, comic, grid, collage, anger vein, chibi",
                "choker" if "choker" not in custom.lower() else "",
            )
            if sid != "01_neutral" and neutral_init_fn:
                use_lora = lora_str
                denoise = 0.82 if sid == "02_talk" else (0.72 if sid == "05_flat" else 0.80)
                use_ip = ip_weight
                init_fn, mask_fn, canny_fn, use_ref, use_wt, use_end = neutral_init_fn, neutral_mask_fn, neutral_canny_fn, neutral_init_fn, "linear", 0.58
            else:
                use_lora = lora_str
                use_ref, use_ip, use_wt, use_end = expr_face_ref_fn, ip_weight, "linear", 0.60

        # Decouple derived slots from standing's exact noise layout while keeping custom user seeds and stable all/expr_all offsets.
        if ref_seed is not None and seed_base == int(ref_seed):
            eff_seed_base = 1000 if kind == "expr" else (seed_base + 101)
        else:
            eff_seed_base = seed_base
        expr_idx = next((ei for ei, es in enumerate(s for s in DERIVED_SLOTS if s[2] == "expr") if es[0] == sid), idx - 1) if kind == "expr" else (idx - 1)
        slot_seed = eff_seed_base if len(targets) == 1 else eff_seed_base + expr_idx * 7
        if log:
            log(f"[{idx}/{len(targets)}] 파생 일러스트 생성 중: {label} (seed={slot_seed})")
        src = _exec_slot(
            pos=pos, neg=use_neg, seed=slot_seed, steps=steps, cfg=cfg, lora_str=use_lora, comfy_dir=comfy_dir,
            ref_fn=use_ref, ip_weight=use_ip, ip_end=use_end, ip_weight_type=use_wt,
            face_ref_fn=use_face_ref, face_ip_weight=use_face_ip, face_ip_end=use_face_end, face_weight_type=use_face_wt,
            init_fn=init_fn, mask_fn=mask_fn, canny_fn=canny_fn,
            canny_strength=use_canny_str, canny_end=use_canny_end, denoise=denoise,
            prefix=f"BloomBlowAutoTmp/{sid}", is_cancelled=is_cancelled,
        )
        if src is None:
            if log:
                log("파생 생성 중지됨")
            break
        if kind == "expr":
            with Image.open(src) as im_e:
                anc_a = None if sid == "01_neutral" else neutral_alpha
                cleaned_im = _cutout_illust_chroma(
                    im_e, expr_bg_key, comfy_dir=comfy_dir, is_expr=True,
                    anchor_alpha=anc_a, expr_model=expr_model,
                )
            if sid == "01_neutral" and "right" in expr_pose.lower():
                d0 = _head_facing_delta(np.asarray(cleaned_im.convert("RGB")), np.asarray(cleaned_im.getchannel("A")) > 128)
                # Allow front OR right-facing gaze; only retry when clearly looking left.
                need_retry = d0 < -0.08
                if need_retry:
                    if log:
                        log(f"[01_neutral] 좌측 시선 감지({d0:+.3f}) → 정면/우측 각도 재시도 (seed={slot_seed + 31})...")
                    src2 = _exec_slot(
                        pos=pos, neg=use_neg, seed=slot_seed + 31, steps=steps, cfg=cfg, lora_str=use_lora, comfy_dir=comfy_dir,
                        ref_fn=expr_face_ref_fn, ip_weight=min(max(ip_weight, 0.42), 0.50), ip_end=0.72, ip_weight_type="style transfer",
                        face_ref_fn=use_face_ref, face_ip_weight=use_face_ip, face_ip_end=0.62, face_weight_type=use_face_wt,
                        init_fn=init_fn, mask_fn=mask_fn, canny_fn=canny_fn,
                        canny_strength=use_canny_str, canny_end=use_canny_end, denoise=denoise,
                        prefix=f"BloomBlowAutoTmp/{sid}_r", is_cancelled=is_cancelled,
                    )
                    if src2:
                        with Image.open(src2) as im_e2:
                            cleaned2 = _cutout_illust_chroma(
                                im_e2, expr_bg_key, comfy_dir=comfy_dir, is_expr=True,
                                anchor_alpha=None, expr_model=expr_model,
                            )
                        d1 = _head_facing_delta(np.asarray(cleaned2.convert("RGB")), np.asarray(cleaned2.getchannel("A")) > 128)
                        if d1 > d0:
                            cleaned_im = cleaned2
                        elif d0 < 0.0:
                            cleaned_im = cleaned_im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                    elif d0 < 0.0:
                        cleaned_im = cleaned_im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            cleaned_im.save(dst, "PNG")
            if sid == "01_neutral":
                neutral_alpha = np.asarray(cleaned_im.getchannel("A")).astype(np.float32) / 255.0
                _prep_neutral_anchor()
        else:
            # Cut out chroma background directly to transparent RGBA and align fighting skin tone to standing.
            with Image.open(src) as im_f:
                w_im = _cutout_illust_chroma(im_f, fight_bg_key, comfy_dir=comfy_dir, is_expr=False)
                if sid == "fighting_pose":
                    w_im = _align_skin_tone(w_im, ref_skin_lab, strength=0.95)
                w_im.save(dst, "PNG")
        bak_expr = os.path.join(expr_dir, "_before_ai", f"{sid}.png")
        if os.path.isfile(bak_expr):
            os.remove(bak_expr)
        last_out = dst
        if sid == "fighting_pose":
            with open(dst + ".json", "w", encoding="utf-8") as mf:
                json.dump({"custom_prompt": custom, "custom_parts": parts_obj, "body_type": body_type, "seed": slot_seed}, mf, ensure_ascii=False, indent=2)
            cand_p = os.path.join(fight_dir, f"fighting_pose_seed{slot_seed}.png")
            shutil.copy2(dst, cand_p)
            with open(cand_p + ".json", "w", encoding="utf-8") as mf:
                json.dump({"custom_prompt": custom, "custom_parts": parts_obj, "body_type": body_type, "seed": slot_seed}, mf, ensure_ascii=False, indent=2)
            last_out = cand_p
        if set_progress:
            set_progress(idx)
        if set_last_output:
            set_last_output(last_out)

    sheet_p = assemble_expressions_sheet(expr_dir) if any(s[2] == "expr" for s in targets) else None
    gmf.release_ort_cache()
    if log:
        log(f"파생 일러스트 완료 ({len(targets)}종)" + (" · expressions_sheet.png 갱신" if sheet_p else ""))
    return last_out


def infer_style_from_text(text: str, hair_text: str = "") -> str:
    hlow = (hair_text or text).lower()
    low = text.lower()
    is_long = any(k in hlow for k in ("very long", "waist-length", "long hair")) or bool(re.search(r"\blong\b", hlow))
    half_up = any(k in low for k in ("two-side up", "two side up", "half twin", "half-twin", "half up", "half-up"))
    for keys, style in [
        (("twintail", "twin tail", "twin drill", "pigtail"), "short_twin"),
        (("high pony",), "high_pony"),
        (("side pony",), "side_pony"),
        (("low pony",), "low_pony"),
        (("ponytail",), "high_pony"),
        (("braid",), "braid"),
        (("bun", "odango"), "bun"),
    ]:
        if any(k in low for k in keys):
            return style
    if is_long:
        return "long"
    if any(k in hlow for k in ("bob",)) or "bob" in low:
        return "bob"
    if any(k in low for k in ("medium", "shoulder-length")):
        return "medium"
    if half_up:
        return "short_twin"
    if "short hair" in hlow or re.search(r"\bshort\b", hlow):
        return "short"
    return "medium"


def _extract_png_wf_info(im: Image.Image) -> tuple[str, int | None]:
    raw = im.info.get("prompt")
    if not raw:
        return "", None
    try:
        wf = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        return "", None
    if not isinstance(wf, dict):
        return "", None
    pos_text, wf_seed = "", None
    for node in wf.values():
        if isinstance(node, dict) and "KSampler" in str(node.get("class_type", "")):
            inp = node.get("inputs") or {}
            if wf_seed is None and inp.get("seed") is not None:
                try:
                    wf_seed = int(inp["seed"])
                except Exception:
                    pass
            pos_ref = inp.get("positive")
            if not pos_text and isinstance(pos_ref, list) and pos_ref:
                target = wf.get(str(pos_ref[0])) or {}
                pos_text = str((target.get("inputs") or {}).get("text", ""))
            if pos_text and wf_seed is not None:
                break
    if not pos_text:
        return "", wf_seed
    parts = [p.strip() for p in pos_text.split(",") if p.strip() and p.strip().lower() not in _BOILERPLATE_TAGS]
    return ", ".join(parts), wf_seed


def extract_png_custom_prompt(im: Image.Image) -> str:
    return _extract_png_wf_info(im)[0]


def _read_ref_seed(ref_path: str, meta: dict | None = None) -> int | None:
    if isinstance(meta, dict) and meta.get("seed") is not None:
        try:
            return int(meta["seed"])
        except Exception:
            pass
    if ref_path and os.path.isfile(ref_path):
        if meta is None and os.path.isfile(ref_path + ".json"):
            try:
                with open(ref_path + ".json", "r", encoding="utf-8") as mf:
                    rj = json.load(mf)
                if rj.get("seed") is not None:
                    return int(rj["seed"])
            except Exception:
                pass
        try:
            with Image.open(ref_path) as im:
                return _extract_png_wf_info(im)[1]
        except Exception:
            pass
    return None


def sample_part_hex(
    rgb: np.ndarray,
    alpha: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    skip_skin: bool = True,
    skip_red: bool = True,
) -> str:
    crop = rgb[y0:y1, x0:x1]
    am = alpha[y0:y1, x0:x1] > 128
    if not np.any(am):
        return ""
    px = crop[am].astype(np.int16)
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    skin = (r > g + 14) & (g > b + 6) & (r > 135) if skip_skin else np.zeros(len(px), dtype=bool)
    # Only drop pure background specks (>252 neutral), keeping white outfits intact
    pure_bg = (np.minimum(np.minimum(r, g), b) > 252) & (np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b) < 8)
    dark_line = np.maximum(np.maximum(r, g), b) < 22
    keep = (~skin) & (~pure_bg) & (~dark_line)
    if skip_red:
        red_glove = (r > 140) & (r > g * 1.55) & (r > b * 1.55)
        if np.any(keep & (~red_glove)):
            keep &= ~red_glove
    pts = px[keep] if np.any(keep) else px[~skin] if np.any(~skin) else px
    med = np.median(pts, axis=0).astype(int)
    return f"#{med[0]:02x}{med[1]:02x}{med[2]:02x}"


def _describe_hair_hex(hair_hex: str) -> str:
    rgb = gmf.parse_color(hair_hex)
    if not rgb:
        return ""
    r, g, b = rgb
    mx, mn = max(r, g, b), min(r, g, b)
    sat = mx - mn
    if mx < 75:
        return "black hair"
    if sat < 26:
        if mn > 205:
            return "white hair"
        if mn > 145:
            return "silver hair"
        return "gray hair"
    if r >= 175 and g >= 145 and (g - b) >= 28 and (r - g) <= 65:
        return "blonde hair"
    if r > g + 35 and r > b + 20:
        if g > 110 and (g - b) <= 32:
            return "pink hair"
        if g > 95 and (g - b) > 32:
            return "orange hair"
        return "red hair"
    if r > g + 22 and b > g + 22:
        return "purple hair"
    if g > r + 20 and g >= b - 10:
        return "teal hair" if b > r + 25 else "green hair"
    if b > r + 20:
        return "blue hair"
    return "brown hair"


_COLOR_SYNONYMS = {"golden": "gold", "grey": "gray"}


def _normalize_extracted_color(name: str) -> str:
    c = _COLOR_SYNONYMS.get((name or "").strip().lower(), (name or "").strip().lower())
    if not c:
        return ""
    if c in gmf.SKIRT_COLORS:
        return c
    rgb = gmf.CLOTH_COLOR_ALIASES.get(c)
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}" if rgb else ""


def _extract_part_color(cl: str, part_re: str) -> str:
    """Extract color word closest to the target part (handles 'black boxing gloves with white cuffs')."""
    color_alt = "|".join(re.escape(c) for c in gmf.CLOTH_COLOR_ALIASES)
    matches = re.findall(rf"\b({color_alt})(?:\s+\w+){{0,2}}\s+{part_re}", cl)
    if matches:
        return _normalize_extracted_color(matches[-1])
    if "glove" in part_re and " with " in cl:
        return _normalize_extracted_color(gmf.first_color_name(cl.split(" with ", 1)[0], gmf.CLOTH_COLOR_ALIASES))
    return _normalize_extracted_color(gmf.first_color_name(cl, gmf.CLOTH_COLOR_ALIASES))


def extract_from_ref(ref_path: str) -> dict:
    """Extract style, hair prompt, and outfit/glove/eye colors from standing/fighting image (+ sidecar or PNG prompt)."""
    with Image.open(ref_path) as im:
        png_cp, png_seed = _extract_png_wf_info(im)
        cut = cutout_solid_bg(im) if im.mode != "RGBA" else im.convert("RGBA")
        arr = np.asarray(cut)
    rgb, alpha = arr[:, :, :3], arr[:, :, 3]
    bbox = cut.getchannel("A").point(lambda v: 255 if v > 25 else 0).getbbox() or (0, 0, rgb.shape[1], rgb.shape[0])
    x0, y0, x1, y1 = bbox
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)

    shorts_hex = sample_part_hex(rgb, alpha, y0 + int(bh * 0.43), y0 + int(bh * 0.56), x0 + int(bw * 0.25), x0 + int(bw * 0.75))
    bra_hex = sample_part_hex(rgb, alpha, y0 + int(bh * 0.26), y0 + int(bh * 0.37), x0 + int(bw * 0.30), x0 + int(bw * 0.70))
    accent_color = shorts_hex or bra_hex or "#2a2e36"

    # Crown strip (2%..10% height) is pure hair without forehead skin or raised boxing gloves
    hair_hex = sample_part_hex(rgb, alpha, y0 + int(bh * 0.02), y0 + int(bh * 0.10), x0 + int(bw * 0.38), x0 + int(bw * 0.62), skip_skin=False, skip_red=False)
    style = "medium"
    hair_prompt = ""
    eye_color = ""
    cuff_color = ""
    glove_color = ""
    boot_color = ""
    shorts_color = ""
    source = "image"

    cp = ""
    raw_parts = None
    body_type = "standard"
    meta_seed = None
    meta_path = ref_path + ".json"
    if os.path.isfile(meta_path):
        with open(meta_path, encoding="utf-8") as mf:
            meta = json.load(mf)
        cp = meta.get("custom_prompt", "")
        raw_parts = meta.get("custom_parts")
        body_type = normalize_body_type(meta.get("body_type") or (raw_parts.get("body") if isinstance(raw_parts, dict) else ""))
        if meta.get("seed") is not None:
            try:
                meta_seed = int(meta["seed"])
            except Exception:
                pass
    if not cp and png_cp:
        cp = png_cp

    parts_obj = None
    if cp or raw_parts:
        source = "prompt+image"
        parts_obj = parse_custom_parts(cp, raw_parts)
        if body_type == "standard" and parts_obj.get("body") != "standard":
            body_type = parts_obj["body"]
        parts_obj["body"] = body_type
        cp = join_custom_parts(parts_obj, include_lower=True) or cp
        hair_prompt = gmf.compose_modular_hair_prompt(
            parts_obj["hair"], parts_obj.get("hair_back", ""), parts_obj.get("hair_bangs", ""),
        ) if parts_obj.get("hair_back") else parts_obj["hair"]
        style = infer_style_from_text(cp, hair_prompt)
        if parts_obj["eyes"]:
            eye_color = _extract_part_color(parts_obj["eyes"].lower(), r"eyes?\b")
        top_bot_col = _normalize_extracted_color(
            gmf.first_color_name((parts_obj["top"] or "").lower(), gmf.CLOTH_COLOR_ALIASES)
            or gmf.first_color_name((parts_obj["bottom"] or "").lower(), gmf.CLOTH_COLOR_ALIASES)
        )
        if top_bot_col:
            accent_color = top_bot_col
        if parts_obj["bottom"]:
            shorts_color = _extract_part_color(parts_obj["bottom"].lower(), r"(?:shorts|skirt|pants|trousers|jeans|leggings|trunks|bottom)\b")
        if parts_obj["gloves"]:
            glv_l = parts_obj["gloves"].lower()
            glove_color = _extract_part_color(glv_l, r"(?:boxing\s+)?gloves?\b")
            if "cuff" in glv_l:
                cuff_color = _extract_part_color(glv_l, r"cuffs?\b")
        if parts_obj["boots"]:
            boot_color = _extract_part_color(parts_obj["boots"].lower(), r"(?:boxing\s+)?(?:boots?|shoes?)\b")

    if hair_prompt and not gmf.first_color_name(hair_prompt, gmf.EXTRA_HAIR_COLORS):
        hword = _describe_hair_hex(hair_hex)
        if hword:
            hair_prompt = f"{hword}, {hair_prompt}"
    elif not hair_prompt and hair_hex:
        hword = _describe_hair_hex(hair_hex) or "brown hair"
        hair_prompt = f"{hword}, {style} hair, side-swept bangs"

    exp_back = str(parts_obj.get("hair_back") or "").strip() if parts_obj else ""
    exp_bangs = str(parts_obj.get("hair_bangs") or "").strip() if parts_obj else ""
    if exp_back:
        hair_back, hair_bangs = exp_back, exp_bangs
    else:
        hair_back, hair_bangs = gmf.infer_modular_hair(hair_prompt, cp)
    return {
        "style": style,
        "hair_back": hair_back,
        "hair_bangs": hair_bangs,
        "hair_part": hair_back,
        "hair_sub": hair_bangs,
        "body_type": body_type,
        "hair_prompt": hair_prompt,
        "hair_hex": hair_hex,
        "accent_color": accent_color,
        "shorts_color": shorts_color,
        "eye_color": eye_color,
        "glove_color": glove_color,
        "cuff_color": cuff_color,
        "boot_color": boot_color,
        "skirt": "skirt" in ((parts_obj.get("bottom") if parts_obj else cp) or "").lower(),
        "skirt_prompt": (parts_obj.get("bottom") or "").strip() if (parts_obj and "skirt" in (parts_obj.get("bottom") or "").lower()) else "",
        "topless": parts_obj["topless"] if parts_obj else gmf.detect_topless(cp),
        "custom_prompt": cp,
        "custom_parts": parts_obj,
        "seed": meta_seed if meta_seed is not None else png_seed,
        "source": source,
    }


def place_portrait_1086(src_path: str, comfy_dir: str = "") -> bytes:
    """Cutout and ground portrait onto a 1086x1448 RGBA canvas for BBPACK/1."""
    with Image.open(src_path) as im:
        cut = cutout_portrait_clean(im, comfy_dir=comfy_dir) if im.mode != "RGBA" else Image.fromarray(_defringe_white_rgba(np.asarray(im.convert("RGBA"))), mode="RGBA")
    bbox = cut.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
    assert bbox, f"투명 배경 외 전경이 비어 있습니다: {src_path}"
    left, top, right, bottom = bbox
    w, h = right - left, bottom - top
    tw, th = 1086, 1448
    scale = min(tw * 0.97 / w, th * 0.955 / h, 2.0)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    if nw > tw or nh > int(th * 0.975):
        s2 = min(tw / w, (th * 0.975) / h)
        nw, nh = max(1, round(w * s2)), max(1, round(h * s2))
    crop = cut.crop(bbox).resize((nw, nh), Image.Resampling.LANCZOS)
    x = max(0, (tw - nw) // 2)
    y = max(0, round(th * 0.975 - nh))
    out = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    out.paste(crop, (x, y), crop)
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


def build_bbpack(
    base_dir: str,
    motions_dir: str,
    params: dict,
    standing_path: str,
    fighting_path: str = "",
    log=None,
    set_total=None,
    set_progress=None,
    is_cancelled=None,
) -> str | None:
    """Package validated standing, fighting_pose, 4x2 expression sheet, metadata, and 24 motion atlases into .bbpack."""
    expr_dir = project_illust_dirs(base_dir)["expressions"]
    sheet_path = find_derived_file(base_dir, "expressions_sheet", "expressions_sheet.png")
    if not os.path.isfile(sheet_path):
        target_expr = expr_dir if os.path.isdir(expr_dir) else os.path.join(base_dir, "derived")
        sheet_path = assemble_expressions_sheet(target_expr) or ""
    assert sheet_path and os.path.isfile(sheet_path), "표정 시트(expressions_sheet.png)가 없습니다. 4단계에서 표정 8종을 먼저 생성하세요."

    family = (params.get("family_name") or "").strip() or "花守"
    given = (params.get("given_name") or "").strip() or "さくら"
    country = (params.get("country_id") or "KR").strip().upper()
    age = max(18, min(45, int(params.get("age", 22))))
    arch_id = (params.get("archetype_id") or "balance").strip()
    if arch_id not in BBPACK_ARCHETYPES:
        arch_id = "balance"
    base_stats, sub_stats = BBPACK_ARCHETYPES[arch_id]
    creator = (params.get("creator") or "bloomblow-studio").strip()[:40] or "bloomblow-studio"
    style = (params.get("style") or "medium").strip()
    motif = (params.get("motif") or "").strip()[:24]
    catch = (params.get("catch") or "").strip()[:40]
    profile = (params.get("profile") or "").strip()[:400]
    rights_confirmed = bool(params.get("rights_confirmed", True))
    provenance_note = (params.get("provenance_note") or "").strip()[:200]
    accent_val = (params.get("theme_color") or params.get("accent_color") or "").strip()
    accent_rgb = gmf.parse_color(accent_val)
    theme_hex = f"#{accent_rgb[0]:02X}{accent_rgb[1]:02X}{accent_rgb[2]:02X}" if accent_rgb else None
    name_order = "given-first" if params.get("name_order") == "given-first" else "family-first"
    sns_handle = re.sub(r"[^A-Za-z0-9_]", "", (params.get("sns_handle") or "").lstrip("@"))[:24]
    hash_jp = re.sub(r"[#\s]+", "", (params.get("hashtag_jp") or ""))[:32]
    hash_en = re.sub(r"[^A-Za-z0-9]", "", (params.get("hashtag_en") or ""))[:32]
    growth = (params.get("growth_curve") or "STANDARD").strip()
    if growth not in ("EARLY", "STANDARD", "LATE", "GENIUS", "HARD_WORKER", "UNSTABLE"):
        growth = "STANDARD"
    classification = (params.get("classification") or "控えめ努力型").strip()
    style_range = params.get("combat_range") if params.get("combat_range") in ("ミドル", "ロング", "ショート") else "ミドル"
    style_offense = params.get("combat_offense") if params.get("combat_offense") in ("ボクサー", "カウンター", "スウォーマー", "ボディハンター", "スラッガー") else "ボクサー"
    style_defense = params.get("combat_defense") if params.get("combat_defense") in ("ガード", "スリップ", "フットワーク", "タフネス") else "フットワーク"
    garden_role = params.get("garden_role") if params.get("garden_role") in ("BOTH", "NPC_ONLY", "DISABLED") else "BOTH"
    garden_place = params.get("garden_placement") if params.get("garden_placement") in ("undebuted", "domestic_unranked", "domestic_ranker", "regional_ranker", "world_ranker") else "domestic_unranked"
    garden_band = params.get("garden_band") if params.get("garden_band") in ("UPPER", "MIDDLE", "LOWER") else "MIDDLE"

    found_motions: dict[str, list[tuple[int, str]]] = {}
    for frame_stem, fp in gmf.iter_motion_frame_files(motions_dir).items():
        mot, ord_s = frame_stem.rsplit("-", 1)
        if mot in SEED_MOTION_IDS and ord_s.isdigit():
            found_motions.setdefault(mot, []).append((int(ord_s), fp))

    include_motions = bool(found_motions)
    if include_motions:
        missing_m = [m for m in SEED_MOTION_IDS if not found_motions.get(m)]
        assert not missing_m, f"모션 24종이 모두 완료되지 않았습니다 (누락: {', '.join(missing_m[:6])}{'...' if len(missing_m) > 6 else ''})."

    steps_total = 3 + (len(SEED_MOTION_IDS) if include_motions else 0)
    if set_total:
        set_total(steps_total)
    if set_progress:
        set_progress(0)

    entries: list[tuple[str, bytes]] = []
    image_manifest = {"standing": "images/standing.png", "expressionSheet": "images/expressions_sheet.png"}
    if log:
        log("[1] 스탠딩 · 표정 시트 규격 변환 중 (1086×1448 RGBA)...")
    entries.append(("images/standing.png", place_portrait_1086(standing_path)))
    if fighting_path and os.path.isfile(fighting_path):
        entries.append(("images/fighting_pose.png", place_portrait_1086(fighting_path)))
        image_manifest["fightingPose"] = "images/fighting_pose.png"
    with open(sheet_path, "rb") as sf:
        entries.append(("images/expressions_sheet.png", sf.read()))
    if set_progress:
        set_progress(1)

    motion_set_file = None
    if include_motions:
        definition = {"kind": "external-motion-atlas-pack", "schemaVersion": 1, "canvasSize": 1254, "motions": {}}
        for idx, mot in enumerate(SEED_MOTION_IDS, 1):
            if is_cancelled and is_cancelled():
                if log:
                    log(".bbpack 생성 중지됨")
                return None
            items = gmf.resolve_motion_frames(mot, found_motions[mot], found_motions.get("hit_small"))
            crops, frames_meta = [], []
            x, y, row_h, max_x = 2, 2, 0, 0
            for order_i, (_, fp) in enumerate(items, 1):
                with Image.open(fp) as im:
                    rgba = im.convert("RGBA")
                    if rgba.size != (1254, 1254):
                        rgba = rgba.resize((1254, 1254), Image.Resampling.LANCZOS)
                    assert rgba.getchannel("A").getbbox(), f"{mot}-{order_i} 투명 이외 픽셀이 없습니다."
                    red, green, blue, alpha = rgba.split()
                    storage = ImageChops.lighter(ImageChops.lighter(red, green), ImageChops.lighter(blue, alpha))
                    left, top, right, _ = storage.getbbox()
                    # Fight clients anchor atlas cells to the bottom and ignore trim.y; keep padding down to Y=1254.
                    bottom = rgba.height
                    bbox = (left, top, right, bottom)
                    w, h = right - left, bottom - top
                    if x + w + 2 > 4096:
                        x, y, row_h = 2, y + row_h + 2, 0
                    frames_meta.append({
                        "order": order_i,
                        "name": f"{mot}_{order_i:02d}",
                        "cell": {"x": x, "y": y, "width": w, "height": h},
                        "trim": {"x": left, "y": top, "width": w, "height": h},
                    })
                    crops.append((rgba.crop(bbox), (x, y)))
                    x += w + 2
                    row_h, max_x = max(row_h, h), max(max_x, x)
            sheet = Image.new("RGBA", (max_x, y + row_h + 2), (0, 0, 0, 0))
            for crop_im, pos in crops:
                sheet.paste(crop_im, pos)
            buf = io.BytesIO()
            sheet.save(buf, format="PNG")
            entries.append((f"motions/{mot}.png", buf.getvalue()))
            definition["motions"][mot] = {"sheet": f"{mot}.png", "frames": frames_meta}
            if log and (idx % 6 == 0 or idx == len(SEED_MOTION_IDS)):
                log(f"모션 아틀라스 패키징 중 ({idx}/{len(SEED_MOTION_IDS)}): {mot}")
            if set_progress:
                set_progress(1 + idx)
        entries.append(("motions/_pack.json", (json.dumps(definition, ensure_ascii=False, indent=2) + "\n").encode("utf-8")))
        motion_set_file = "motions/_pack.json"

    now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    boxer_id = f"seed.studio.{uuid.uuid4()}"
    boxer = {
        "schemaVersion": 1,
        "id": boxer_id,
        "createdAt": now_iso,
        "updatedAt": now_iso,
        "slotIndex": None,
        "art": {"standingFit": "fullbody", "cells": {}, "presentation": {}},
        "look": {"hairId": style, "colors": dict(SEED_DEFAULT_COLORS), "themeColor": theme_hex},
        "identity": {
            "familyName": family,
            "givenName": given,
            "nameOrder": name_order,
            "snsHandle": sns_handle,
            "hashtagNameJp": hash_jp,
            "hashtagNameEn": hash_en,
            "countryId": country,
            "age": age,
            "motif": motif,
            "motifImage": "",
            "catch": catch,
            "profile": profile,
        },
        "talent": {
            "archetypeId": arch_id,
            "growthCurveType": growth,
            "classification": classification,
            "combatStyle": {"range": style_range, "offense": style_offense, "defense": style_defense},
            "baseStats": base_stats,
            "subStats": sub_stats,
        },
        "garden": {"role": garden_role, "initialPlacement": garden_place, "rankBand": garden_band, "registeredAt": None},
        "provenance": {"creator": creator, "method": "generated", "aiUsed": True, "rightsConfirmed": rights_confirmed, "note": provenance_note},
    }
    manifest = {
        "format": "BBPACK/1",
        "kind": "seed-boxer",
        "schemaVersion": 1,
        "id": boxer_id,
        "version": "1.0.0",
        "title": f"{family} {given}".strip(),
        "creator": creator,
        "createdAt": now_iso,
        "generator": "bloom-blow-the-seed/studio",
        "provenance": boxer["provenance"],
        "content": {
            "boxer": "boxer.json",
            "images": image_manifest,
            "sources": [],
            **({"motionSet": motion_set_file} if motion_set_file else {}),
        },
    }
    entries.insert(0, ("boxer.json", (json.dumps(boxer, ensure_ascii=False, indent=2) + "\n").encode("utf-8")))
    entries.insert(0, ("manifest.json", (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")))

    out_name = os.path.basename((params.get("output_name") or "").strip() or f"{family}_{given}.bbpack")
    if not out_name.lower().endswith(".bbpack"):
        out_name += ".bbpack"
    out_bbpack = os.path.join(base_dir, out_name)
    with zipfile.ZipFile(out_bbpack, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arc, data in entries:
            zf.writestr(arc, data)
    if set_progress:
        set_progress(steps_total)
    mb = os.path.getsize(out_bbpack) / (1024 ** 2)
    if log:
        log(f".bbpack 생성 완료 ({mb:.1f} MB): {out_bbpack}")
    return out_bbpack


def import_bbpack(bbpack_bytes: bytes, base_dir: str, motions_dir: str, log=None) -> dict:
    """Extract a BBPACK/1 archive into project folders and return studio project_state fields."""
    os.makedirs(base_dir, exist_ok=True)
    dirs = project_illust_dirs(base_dir)
    for d in (dirs["standing"], dirs["fighting"], dirs["expressions"]):
        os.makedirs(d, exist_ok=True)

    with zipfile.ZipFile(io.BytesIO(bbpack_bytes), "r") as zf:
        names = set(zf.namelist())
        assert "manifest.json" in names and "boxer.json" in names, "올바른 BBPACK/1 파일이 아닙니다 (manifest/boxer.json 누락)."
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest.get("format") == "BBPACK/1", f"지원하지 않는 포맷입니다: {manifest.get('format')}"
        boxer = json.loads(zf.read("boxer.json").decode("utf-8"))

        img_map = (manifest.get("content") or {}).get("images") or {}
        stand_arc = img_map.get("standing") or "images/standing.png"
        standing_path = ""
        if stand_arc in names:
            standing_path = os.path.join(dirs["standing"], "standing_bbpack.png")
            with open(standing_path, "wb") as f:
                f.write(zf.read(stand_arc))

        fight_arc = img_map.get("fightingPose") or "images/fighting_pose.png"
        fighting_path = ""
        if fight_arc in names:
            fighting_path = os.path.join(dirs["fighting"], "fighting_pose.png")
            with open(fighting_path, "wb") as f:
                f.write(zf.read(fight_arc))

        sheet_arc = img_map.get("expressionSheet") or "images/expressions_sheet.png"
        expr_count = 0
        if sheet_arc in names:
            sheet_bytes = zf.read(sheet_arc)
            with open(os.path.join(dirs["expressions"], "expressions_sheet.png"), "wb") as f:
                f.write(sheet_bytes)
            shutil.rmtree(os.path.join(dirs["expressions"], "_before_ai"), ignore_errors=True)
            expr_slots = [s for s in DERIVED_SLOTS if s[2] == "expr"]
            with Image.open(io.BytesIO(sheet_bytes)) as sh_im:
                sh_rgba = sh_im.convert("RGBA")
                cw, ch = sh_rgba.width // 4, sh_rgba.height // 2
                for i, (sid, _, _, _) in enumerate(expr_slots):
                    cx, cy = (i % 4) * cw, (i // 4) * ch
                    cell = sh_rgba.crop((cx, cy, cx + cw, cy + ch))
                    if cell.getchannel("A").getbbox():
                        cell.save(os.path.join(dirs["expressions"], f"{sid}.png"), "PNG")
                        expr_count += 1

        look = boxer.get("look") or {}
        style = (look.get("hairId") or "medium").strip() or "medium"
        motion_count = 0
        mset_arc = (manifest.get("content") or {}).get("motionSet") or "motions/_pack.json"
        if mset_arc in names:
            os.makedirs(motions_dir, exist_ok=True)
            prev_dir = os.path.join(motions_dir, "_dark_preview")
            os.makedirs(prev_dir, exist_ok=True)
            shutil.rmtree(os.path.join(motions_dir, "_before_ai"), ignore_errors=True)
            mdef = json.loads(zf.read(mset_arc).decode("utf-8"))
            canvas_sz = int(mdef.get("canvasSize") or 1254)
            style_dir = os.path.join(gmf.SEED_ROOT, style)
            valid_by_motion = {}
            if os.path.isdir(style_dir):
                for fr in gmf.list_all_frames(style):
                    mot_k, ord_k = fr.rsplit("-", 1)
                    if ord_k.isdigit():
                        valid_by_motion.setdefault(mot_k, []).append((int(ord_k), fr))
                for mot_k in valid_by_motion:
                    valid_by_motion[mot_k] = [x[1] for x in sorted(valid_by_motion[mot_k], key=lambda t: t[0])]
            mbase = os.path.dirname(mset_arc)
            for mot, minfo in (mdef.get("motions") or {}).items():
                sheet_rel = minfo.get("sheet") or f"{mot}.png"
                sheet_p = f"{mbase}/{sheet_rel}".lstrip("/") if mbase else sheet_rel
                if sheet_p not in names:
                    continue
                pack_frames = sorted(minfo.get("frames") or [], key=lambda x: int(x.get("order") or 0))
                if valid_by_motion:
                    targets = valid_by_motion.get(mot) or []
                    if not targets:
                        continue
                    # Drop prepended shared frames (e.g. hit_small-1 on hit_hook_small/big) when matching style frames
                    if len(pack_frames) > len(targets):
                        pack_frames = pack_frames[-len(targets):]
                    pairs = list(zip(targets, pack_frames))
                else:
                    pairs = [(f"{mot}-{int(fm.get('order') or 0)}", fm) for fm in pack_frames]
                with Image.open(io.BytesIO(zf.read(sheet_p))) as ms_im:
                    ms_rgba = ms_im.convert("RGBA")
                    for fr_name, fm in pairs:
                        c, tr = fm["cell"], fm["trim"]
                        patch = ms_rgba.crop((c["x"], c["y"], c["x"] + c["width"], c["y"] + c["height"]))
                        full = Image.new("RGBA", (canvas_sz, canvas_sz), (0, 0, 0, 0))
                        full.paste(patch, (int(tr["x"]), int(tr["y"])))
                        out_p = gmf.motion_frame_path(motions_dir, fr_name, create_dir=True)
                        full.save(out_p, "PNG")
                        gmf.write_dark_preview(out_p, os.path.join(prev_dir, f"{fr_name}_dark.png"))
                        motion_count += 1
            if os.path.isdir(prev_dir) and any(fn.endswith("_dark.png") for fn in os.listdir(prev_dir)):
                gmf.export_motion_gifs(prev_dir, motions_dir)

    ident = boxer.get("identity") or {}
    tal = boxer.get("talent") or {}
    cstyle = tal.get("combatStyle") or {}
    garden = boxer.get("garden") or {}
    prov = boxer.get("provenance") or {}
    project_state = {
        "motStyle": style,
        "motAccent": (look.get("themeColor") or "").strip(),
        "standRef": standing_path,
        "motRef": fighting_path or standing_path,
        "bbFamily": ident.get("familyName") or "",
        "bbGiven": ident.get("givenName") or "",
        "bbNameOrder": ident.get("nameOrder") or "family-first",
        "bbAge": int(ident.get("age") or 22),
        "bbCountry": ident.get("countryId") or "JP",
        "bbClass": tal.get("classification") or "控えめ努力型",
        "bbArch": tal.get("archetypeId") or "balance",
        "bbGrowth": tal.get("growthCurveType") or "STANDARD",
        "bbRange": cstyle.get("range") or "ミドル",
        "bbOffense": cstyle.get("offense") or "ボクサー",
        "bbDefense": cstyle.get("defense") or "フットワーク",
        "bbMotif": ident.get("motif") or "",
        "bbCatch": ident.get("catch") or "",
        "bbProfile": ident.get("profile") or "",
        "bbSns": ident.get("snsHandle") or "",
        "bbHashJp": ident.get("hashtagNameJp") or "",
        "bbHashEn": ident.get("hashtagNameEn") or "",
        "bbGardenRole": garden.get("role") or "BOTH",
        "bbGardenPlace": garden.get("initialPlacement") or "domestic_unranked",
        "bbGardenBand": garden.get("rankBand") or "MIDDLE",
        "bbCreator": prov.get("creator") or "bloomblow-studio",
        "bbNote": prov.get("note") or "",
        "bbRights": bool(prov.get("rightsConfirmed", True)),
    }
    if log:
        log(f".bbpack 불러오기 완료: 표정 {expr_count}종, 모션 {motion_count}프레임")
    return {
        "ok": True,
        "title": manifest.get("title") or "",
        "expr_count": expr_count,
        "motion_count": motion_count,
        "project_state": project_state,
    }
