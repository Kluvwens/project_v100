# Build ComfyUI API graphs for the bot from the tested settings in ../make-workflows.py (see OPTIMIZATIONS.md),
# so the bot, the sidebar workflows and the test scripts all share one source of truth.
import importlib.util
import os
import re

_spec = importlib.util.spec_from_file_location(
    "make_workflows", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "make-workflows.py"))
mw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mw)

# text encoder, CLIPLoader type, VAE, empty-latent node
ANIMA = ("qwen_3_06b_base_fp16.safetensors", "stable_diffusion", "qwen_image_vae.safetensors", "EmptyLatentImage")
KREA = ("qwen3vl_4b_fp8_scaled.safetensors", "krea2", "qwen_image_vae.safetensors", "EmptyLatentImage")
MOSS = ("qwen3.5_9b_fp8_gptq.safetensors", "moss_image", "flux2-vae_small.safetensors", "EmptyFlux2LatentImage")

H3IMG_UNET = "minimax_h3_fl2va_pruned_fp8_scaled.safetensors"
# key: (label shown in Discord, family, diffusion model file). The order is the /imagine list order (user's call
# 2026-10-31: Qwen base and redqw21 just above H3, H3 last).
MODELS = {
    "animaika": ("Anima · animaika v49", "anima", "animaika_v49_fp16.safetensors"),
    "novafurry": ("Anima · novaFurry v30", "anima", "novaFurryAM_v30_fp16.safetensors"),
    "novaorange": ("Anima · novaOrange v30A", "anima", "novaOrangeAM_v30A_fp16.safetensors"),
    "rdbt": ("Anima · rdbt v30", "anima", "rdbtAnima_v30BaseSma_fp16.safetensors"),
    "wulver": ("Krea 2 · Wulver v0.5", "krea", "Wulver_v0.5_fp8_e4m3fn.safetensors"),
    "kroma": ("Krea 2 · Kroma v0.3.1", "krea", "kroma-v0.3.1-turbo-opd_fp8_scaled.safetensors"),
    "moss": ("MOSS · SFT (best at text in images)", "moss", "moss_image_sft_fp16.safetensors"),
    # MOSS-Image Base, what SnapRef Moss v4 was trained on (2026-12-24, setup/snapref-moss-test.py): with SFT's 4-step
    # LoRA it keeps a character's outfit better than SFT at the same speed; full = the author's 28 steps, CFG 4
    "mossbase": ("MOSS · Base (best for character pictures)", "moss", "moss_image_base_fp16.safetensors"),
    "kromoss": ("MOSS · Kromoss (lodestones finetune)", "kromoss", "kromoss_fp16.safetensors"),
    # user's PornMaster Moss MIX V2 (2026-11-08): released as int8_convrot, decoded to fp16 with setup/int8_to_fp16.py;
    # SFT plus merged changes, so SFT's 4-step LoRA fits (6 s warm, more photo-real faces than SFT)
    "pornmaster": ("MOSS · PornMaster Mix V2 (photo-real, NSFW)", "moss", "pornmaster_moss_mix_v2_fp16.safetensors"),
    "qwen21base": ("Qwen 2.1 · base (official, realistic, /edit)", "qwen21", mw.QI21_BASE),
    "qwen21": ("Qwen 2.1 · redqw21 (realistic, unlocked)", "qwen21", mw.QI21_UNET),
    # NoctQ Uncensored Realism v4.0 (tested 2026-11-02, outputs/noctq-2026-11-02): turbo LoRA fits; full = the
    # author's 25 steps CFG 3 + negative (more texture, ~2x time)
    "noctq": ("Qwen 2.1 · NoctQ (uncensored realism)", "qwen21", mw.QI21_NOCTQ),
    # ChatR Labs Omni step 90k + its own Turbo 8 (user's call 2026-12-05, outputs/loras-2026-12-05): same speed as
    # base (~13 s, edits ~21 s), draws "a dragon" without the upsampler; always 8 steps (no full mode)
    "omni": ("Qwen 2.1 · Omni (ChatR, uncensored)", "qwen21", mw.QI21_OMNI),
    # MiniMax H3 renders one frame of its video model (tested 2026-10-31, OPTIMIZATIONS.md) at ~2 MP. "h3" = Pika
    # 6-step (quality full on it = 20 steps, as in /edit); "h3full" is always 20 steps, listed so people find it
    "h3": ("H3 · Pika 6-step (~1 min)", "h3img", H3IMG_UNET),
    "h3full": ("H3 · 20 steps (~2.5 min)", "h3img", H3IMG_UNET),
    # Pika + lodestones' chroma-h3 stills LoRA at 1.0 (tested 2026-11-01, outputs/chroma-h3-2026-11-01): real anthro
    # characters, more illustrated, reads prompts better, same speed. Always Pika 6-step (quality full = fast)
    "h3chroma": ("H3 · Pika + chroma (~1 min)", "h3img", H3IMG_UNET),
    # official MiniMax-H3-Image (user's call 2026-11-10 after outputs/h3image-2026-11-10): 6-step distilled stills
    # model, 2 MP 15 s (hi-res = 4 MP 26 s; the owner also gets 8 / 16 MP). Best text and edits of the H3s, weaker
    # anthro than Pika + chroma; one edit in ~25 came back unchanged with a crunchy texture (seed 42, fine on seed 7)
    "h3image": ("H3 · Image (official, ~15 s)", "h3image", mw.H3IMAGE_UNET),
    # Ideogram 4.6 (user's call 2026-12-09: on the 16 GB card, IDEOGRAM-4.6.md): best text and layouts; fast 1 MP
    # ~21 s, full 2 MP ~42 s, hi-res 4 MP ~1.9 min (D256 FlashAttention-V100 since 2026-12-09 20:02 UTC; were 25 s /
    # 53 s / 2.7 min). "ideogram46magic" adds Magic Prompt (llama.cpp node since 2026-12-09, ~20 s more; was ~3 min)
    "ideogram46": ("Ideogram 4.6 (posters, text, ~20 s)", "ideogram", mw.IDEO_UNET),
    "ideogram46magic": ("Ideogram 4.6 + Magic Prompt (~45 s)", "ideogram", mw.IDEO_UNET),
}
# only offered in the owner's DMs with the bot (realDream was taken off the server 2026-10-29)
DM_MODELS = {
    "realdream": ("Anima · realDream V5", "anima", "realDream_animaV5_fp16.safetensors"),
}
IMAGINE_MODELS = {**MODELS, **DM_MODELS}
ALL_MODELS = IMAGINE_MODELS
# Two ComfyUIs since 2026-11-24, one per V100. Video and the H3 family (20 GB DiT + 15 GB encoder) run on the 32 GB
# card ("big", :8188); every other image model fits the 16 GB card ("small", :8189), so pictures don't wait behind
# videos and the two don't evict each other's models.
BIG_FAMILIES = {"h3img", "h3image"}


def lane(kind, model=None):
    """Which card a job runs on: "big" (32 GB) or "small" (16 GB). YuE2-3B songs (~8.5-10.8 GB VRAM) run on the
    16 GB card so they don't wait behind H3 videos or the LLM, and the 32 GB card steals waiting fast images."""
    if kind == "video" or (kind == "image" and ALL_MODELS.get(model, (None, None))[1] in BIG_FAMILIES):
        return "big"
    return "small"


# slow models an empty /imagine model never falls back to as "the loaded one" (an H3 edit before it would otherwise
# turn the next quick /imagine into a ~1 min job)
NO_AUTO_MODELS = {"h3", "h3full", "h3chroma", "ideogram46magic"}
# /edit and the Edit this button: base Qwen 2.1 is the default (user's call 2026-10-31: H3 is better, "mostly quite a
# bit better than Qwen 2.1", but ~67 s vs ~19 s, so it's picked on purpose). H3 (one frame of the video model, tested
# 2026-10-31) does relights and restyles that Qwen missed, keeps layout and faces, at 2 MP. Qwen notes, tested
# 2026-10-31: redqw21 moves every edit ~50-80 px left, so repeated edits slide out of frame; base doesn't. Base often
# returns an empty picture for "remove the background", where redqw21 cut out cleanly, and H3 can't make
# transparency at all, so background removal goes to redqw21 unless a model is picked.
EDIT_MODEL = "qwen21base"
EDIT_RGBA_MODEL = "qwen21"
# the choice names carry each model's catch, so people see it while picking instead of after queueing (Discord: ≤100)
# Combining pictures (tested 2026-11-01, bookshop + cat + coffee bag + woman…, test-graphs.py edit): base Qwen
# dropped the woman with 3, 4 and 6 pictures; redqw21 got all 4; H3 Pika got 4/4 and 5/6 at two seeds (187 s for 6).
EDIT_MODELS = {"qwen21base": "base Qwen 2.1 (default, ~19 s; best with 1-2 pictures; weaker at relights, restyles)",
               "qwen21": "redqw21 (unlocked, up to ~4 pictures; nudges the picture left each edit)",
               "noctq": "NoctQ (uncensored realism, ~19 s; full = 25 steps CFG 3, ~1 min)",
               "omni": "Omni (ChatR, uncensored, ~21 s; always 8 steps, no full mode)",
               "h3": "H3 · Pika 6-step (best, ~1 min, +25 s per extra picture; 2+ pictures can zoom in)",
               "h3full": "H3 · 20 steps (most careful, ~2.5 min, a lot slower with many pictures)",
               "h3chroma": "H3 · Pika + chroma (~1 min; more illustrated, pushes restyles further)",
               "h3image": "H3 · Image (official, ~40 s, hi-res 4 MP ~70 s; best text; now and then changes nothing)",
               "ideogram46": "Ideogram 4.6 (~30 s; full/hi-res keep big pictures at 2 MP, ~55 s; leaves the rest untouched)",
               "ideogram46magic": "Ideogram 4.6 + Magic Prompt (rewrites short instructions first, ~10 s more)"}
# the same for the /imagine model list, after the model's name
IMAGINE_HINTS = {"qwen21base": "photo look unless you name a style", "qwen21": "photo look unless you name a style",
                 "noctq": "photo look; full = CFG 3, negative works",
                 "omni": "photo look; uncensored; no full mode",
                 "mossbase": "character + style pictures; up to 6 characters",
                 "h3": "plain sentences", "h3full": "plain sentences",
                 "h3chroma": "sentences or tags, illustrated, good anthro",
                 "h3image": "photos, paintings, text; weak anthro",
                 "ideogram46": "describe it in detail; quote text",
                 "ideogram46magic": "a few words are enough"}


def edit_model(prompt):
    """/edit with no model picked and Edit this: base Qwen, except background removal (redqw21 cuts out reliably)."""
    return EDIT_RGBA_MODEL if mw.QI21_RGBA_EDIT.search(prompt) else EDIT_MODEL


REALISM_WARNING = ("⚠️ **Qwen 2.1** turns most prompts into realistic photos. Name a style (anime, watercolor…) "
                   "if you want something else.")
SHAPES = {"square": (1024, 1024), "portrait": (832, 1216), "landscape": (1216, 832),
          "tall": (768, 1344), "wide": (1344, 768)}
QUALITIES = {
    "fast": "fast (Anima: turbo LoRA, ~5 s)",
    "full": "full (Anima: 30 steps, finetune style, negative works; Qwen: 25 steps; ~30-40 s)",
    "hires": "hi-res 1.5x (Anima, Krea 2, Qwen; ~30-45 s; H3: 3 MP; H3 · Image, Ideogram: 4 MP)",
}
EDIT_QUALITIES = {
    "fast": "fast (H3: Pika 6 steps, ~70 s; H3 · Image ~40 s; Qwen: 8 steps, ~19 s)",
    "full": "full (H3: 20 steps, ~2.5 min; Qwen: 25 steps, ~35 s)",
    "hires": "hi-res (bigger: H3 3 MP, H3 · Image 4 MP, Ideogram 2 MP, Qwen 1.5x; slower)",
}
# owner-only sizes for H3 · Image (user's call 2026-11-10): offered in the quality list only to config admin_ids
# (bot.py qualities_for); they pick H3 · Image when no model is given, other models run them as hi-res
OWNER_QUALITIES = {"8mp": "8 MP (H3 · Image, owner only; ~1 min, edits ~2 min)",
                   "16mp": "16 MP (H3 · Image, owner only; ~2 min, edits ~3.5 min)"}
H3IMAGE_MP = {"fast": 2, "full": 2, "hires": 4, "8mp": 8, "16mp": 16}
# Ideogram 4.6 megapixels per quality: text to image, and edits (output = picture 1's size; every picture adds its own
# tokens, so a 2 MP edit costs like a 4 MP text-to-image)
IDEO_MP = {"fast": 1, "full": 2, "hires": 4}
IDEO_EDIT_MP = {"fast": 1, "full": 2, "hires": 2}


def quality_text(p):
    """The quality as the job lines show it: H3 · Image's and Ideogram's are sizes."""
    family = ALL_MODELS.get(p.get("model"), (None, None))[1]
    if family == "h3image":
        return f"{H3IMAGE_MP.get(p['quality'], 2)} MP"
    if moss_full(p):
        return "full"
    if family == "ideogram":
        return f"{(IDEO_EDIT_MP if p.get('refs') else IDEO_MP).get(p['quality'], 1)} MP"
    return p["quality"]


def edit_input_pixels(model, quality):
    """Max pixel area kept when shrinking /edit attachments before upload (1 MP used to crush hi-res and H3 sources)."""
    _, family, _ = ALL_MODELS[model]
    hires = quality in ("hires", *OWNER_QUALITIES)
    if family == "h3image":
        return min(H3IMAGE_MP.get(quality, 2), 8) * 1024 * 1024
    if family == "ideogram":
        return IDEO_EDIT_MP.get(quality, 1) * 1024 * 1024
    if family == "h3img":
        return mw.H3IMG_HIRES_PIXELS if hires else mw.H3IMG_PIXELS
    if family == "qwen21" and hires:
        return 1536 * 1536
    return 1024 * 1024
H3IMG_RESHAPE = {  # added to an H3 edit made wider (True) or taller (False) than its first picture
    True: " Show more of the scene to the left and right, keep everything at the same size, don't crop it.",
    False: " Show more of the scene above and below, keep everything at the same size, don't crop it."}
RATINGS = ["safe", "sensitive", "nsfw", "explicit"]  # Anima's rating tags
# /imagine `character` picture for the Anima models (user's call 2026-11-06): ArcAnima's Anima Ref Adapter v2 node
# (custom_nodes/ComfyUI-Anima-Ref-Adapter). Tested 2026-11-06 on our finetunes (outputs/matrix-2026-11-06.html):
# keeps the character (and its outfit) in 9/9 scenes; full = ref_guidance 4.5 (~50 s at 832x1216 vs 26 s),
# fast = turbo with ref_guidance 1 (~12 s vs 10 s, the README's turbo recipe). No SPEED with it (it cropped heads).
ANIMA_REF_ADAPTER = "anima_ref_adapter_v2_r64.safetensors"
# Since 2026-11-08 (user's call after outputs/tests-2026-11-07.html) the default is SnapRef v1a
# (custom_nodes/ComfyUI-SnapRef, trained defaults: mode cs, strength 0, no separate reference guidance): same identity
# as the Ref Adapter, full ~30 s vs 50 s, turbo ~10 s vs 14 s. The owner can switch back with /character_adapter; each
# job stores its adapter as params["char_adapter"] (jobs without it use CHARACTER_ADAPTER).
# Since 2026-11-10 SnapRef v2a is a per-job choice (/imagine character_fit: strict, user's call after
# outputs/snapref-v2a-2026-11-10/index.html): same node and speed, keeps the reference outfit far more reliably but
# also copies held props and adapts less to the scene. v1a stays the default ("scene").
# Since 2026-11-29 SnapRef v2s PRE1 (0ppxnhximxr/snapref-v2s) adds Style mode (mode="style", extracts art style
# only while leaving the character out) alongside bit-identical v2a weights for cs/char modes. All three files stay
# installed: v1a ("scene"), v2a ("strict"), and v2s_pre1 ("style", plus optional strict choice in /character_adapter).
# Since 2026-12-16 SnapRef v3 (0ppxnhximxr/snapref-v3, one file for every mode + a two-character branch; the v3 node
# runs v1a/v2a/v2s bit-identically) is the default for characters, user's call after outputs/snapref-v3-2026-12-16:
# same speed as v1a/v2a, holds the outfit like v2a without copying held props, and two different characters in one
# picture (girl + boy 4/4 right vs the stitch hiding or dressing the boy wrong; wolf + fox only 2/4, where the
# v2a stitch was cleaner at fast, so the stitch stays an option). v2a leaves the /imagine menu (v3 does strict
# better), v1a stays as "loose" (outfit adapts to the scene). Style mode in v3 is as subtle as v2s: it becomes
# style_fit "lighter", and v2s with reference guidance ("stronger") the Anima style default.
SNAPREF_ADAPTERS = {"snapref": "snapref_v1a.safetensors", "snapref2": "snapref_v2a.safetensors",
                    "snapref2s": "snapref_v2s_pre1.safetensors", "snapref3": "snapref_v3.safetensors"}
SNAPREF_STYLE_ADAPTER = "snapref_v2s_pre1.safetensors"
SNAPREF_TWO_ADAPTER = "snapref3"   # the only one with a two-character branch
SNAPREF_STITCH_ADAPTER = "snapref2"  # side by side: v2a, the clean one in the 2026-12-16 wolf + fox test
# owner menu; "snapref2s" (v2s PRE1, bit-identical to v2a in cs/char) stays in SNAPREF_ADAPTERS for old jobs only
CHARACTER_ADAPTERS = {"snapref3": "SnapRef v3 (default)", "snapref": "SnapRef v1a (loose: outfit adapts to the scene)",
                      "snapref2": "SnapRef v2a (strict, older)", "refadapter": "Anima Ref Adapter v2 (the old one)"}
# /imagine character_fit choices -> (choice name <= 100 chars, adapter key, snapref mode). Keys are in the job log.
# The choice names carry the tip (user prefers tips up front).
CHARACTER_FITS = {
    "v3": ("v3 (default): keeps looks + exact outfit, fits the scene", "snapref3", "cs"),
    "v3_restyle": ("v3, art style from model/prompt instead of the picture", "snapref3", "char"),
    "loose": ("loose (v1a): outfit can change to suit the scene", "snapref", "cs"),
    "loose_restyle": ("loose (v1a), art style from model/prompt instead of the picture", "snapref", "char"),
}
CHARACTER_ADAPTER = "snapref3"
TWO_NEEDS_V3 = "two characters need SnapRef v3, so v3 was used"
TWO_MAX = ("SnapRef v3 takes two characters at most, so the 3 pictures were put side by side (v2a) instead")
CHARACTER_SKIPPED = "the character picture only works with the Anima and MOSS models, so it was skipped"
# H3 · Pika and H3 · 20 steps also support /imagine style: (1-frame Ref2VA + Ashmotv Style Transfer latetame2 LoRA,
# tested 2026-12-04, outputs/h3-style-2026-12-04/index.html; at the bot's ~2 MP (1760x1184) 2026-12-05, warm:
# Pika 6-step ~25 s, Pika 12-step ~44 s)
H3_STYLE_MODELS = {"h3", "h3full"}
STYLE_SKIPPED = "the style picture only works with the Anima models, MOSS · Base and H3 · Pika / 20 steps, so it was skipped"
# SnapRef Moss v4 (0ppxnhximxr/SnapRef-Moss-v4, custom_nodes/ComfyUI-SnapRef-Moss; setup/snapref-moss-test.py,
# outputs/snapref-moss-2026-12-24): character and style pictures on the MOSS models, its own adapter and node next to
# the Anima SnapRef. Made for MOSS-Image Base, but the few-step SFT / PornMaster / Kromoss recipes keep characters too.
# New compared with Anima: up to six different (user's call 2026-12-25; 5-6 can be iffy) characters, and a character plus a style picture in one image (Mix).
# Tested 2026-12-25: faces are right up to 6 people, outfits swap from 3 on unless the prompt names each person's
# outfit (then right in all 26 test pictures with 3-6 people). Style does next to nothing at 4 or 8 steps (and far
# above its normal strength it copies the picture's clothes), so it is only offered on MOSS Base, always at 28 steps.
MOSS_FAMILIES = {"moss", "kromoss"}
SNAPREF_MOSS_ADAPTER = "snapref_moss_v4.safetensors"
MOSS_BASE = "moss_image_base_fp16.safetensors"
MOSS_NEG = ("text, logo, watermark, signature, blurry face, bad anatomy, extra limbs, malformed hands, duplicate, "
            "split panels")   # MOSS · Base at full (CFG 4), after the user's own negative
# style_fit on MOSS Base (28 steps, 2026-12-25), next to a character (at 1.0) or alone: 1.5 is clearly inked and keeps
# the prompt's scene and clothes, 1.0 is a nudge, 2.0 copied the ink picture's castle and armor in 2 of 3 scenes
MOSS_STYLE_STRENGTH = {"strong": 1.5, "light": 1.0}


def supports_character(model):
    return model in ALL_MODELS and ALL_MODELS[model][1] in {"anima"} | MOSS_FAMILIES


def supports_style(model):
    return model in ALL_MODELS and (ALL_MODELS[model][1] == "anima" or model == "mossbase" or model in H3_STYLE_MODELS)


def supports_both(model):
    """A character and a style picture in one image: only SnapRef Moss was trained on that."""
    return model == "mossbase"


def moss_full(p):
    """MOSS Base's 28-step recipe: at full quality, and always with a style picture (4 steps hardly show the style)."""
    return p.get("model") == "mossbase" and (p.get("quality") == "full" or bool(p.get("style")))


def h3_style_steps(p):
    """Steps of an /imagine H3 style transfer: 6 (Pika) at fast, 12 (Pika res_multistep/beta) for anything more.
    All render at ~2 MP, so hi-res means the 12-step pass too."""
    return 12 if (p["quality"] != "fast" or p["model"] == "h3full" or p.get("style_fit") == "strong") else 6
# /imagine picture_2 to picture_6: more pictures for the SnapRef node's image_2 / image_3 (the same character from
# other angles, or more pictures in the same style); stored as params["picture_2"] / ["picture_3"]
EXTRA_PICTURES = ("picture_2", "picture_3", "picture_4", "picture_5", "picture_6")
ANIMA_PICTURES_MAX = "the Anima models take 3 pictures at most, so the rest were skipped"
# /imagine pictures: what picture_2 / picture_3 are -> (choice name, SnapRef multi_layout). Tested 2026-11-29
# (outputs/snapref-multi-2026-11-29): two different characters fed "separate" bleed into each other (the boy got the
# girl's uniform and hair clip); "stitch" (side by side in one reference, the node's documented way) keeps both.
# Since 2026-12-16 "group" = SnapRef v3 two_characters ("two"); the older side-by-side stitch stays as "stitch".
PICTURE_LAYOUTS = {"same": ("same character (other angles) or same style (default)", "separate"),
                   "group": ("different characters (MOSS up to 6, Anima 2): one per picture; say who is where and their outfit", "two"),
                   "stitch": ("different characters side by side (older; sometimes better for furry pairs)",
                              "stitch")}
# SnapRef "strength (log)" for style mode: 0 = as trained (set from the 2026-11-29 multi-picture test)
STYLE_STRENGTH = 0.0
# /imagine style_fit (user's call 2026-11-29): style mode is subtle; "strong" turns on SnapRef's separate reference
# guidance (one extra model call per step) at STYLE_GUIDANCE[quality]. Stored as params["style_fit"], so Again keeps
# it; params["style_guidance"] (tests) overrides the number.
# Tested 2026-11-29 (outputs/snapref-multi-2026-11-29, section 6), ink / painterly fox / witch pictures: fast 9 turns an
# ink picture into black-and-white manga hatching with the character in colour (3 and 5 weaker, nothing breaks at 9);
# full with the bot's er_sde + quality prefix needs more (9 barely shows, 12 clearly inked, 12 also gave the girl a
# fox nose once). Time: fast 10 -> 15.5 s, full 33 -> 48.5 s, hi-res ~70 s.
# Since 2026-12-16 (user's call after outputs/snapref-v3-2026-12-16): "stronger" is the Anima default (bot.py stores
# it on every new Anima style job), "lighter" = SnapRef v3 style mode. A job without style_fit (made before) keeps
# the old subtle v2s, so Again repeats it. H3 style: "stronger" = 12 steps, its default stays 6 (lighter = 6).
STYLE_FITS = {"strong": ("stronger (Anima + MOSS default; Anima ~1.5x slower; H3: 12 steps), may borrow bits of its character",
                         "strong"),
              "light": ("lighter: a light nudge toward the picture's look (faster on Anima)", "light")}
STYLE_GUIDANCE = {"fast": 9.0, "hires": 9.0, "full": 12.0}
CHAR_AND_STYLE_CONFLICT = ("a character and a style picture together only work with MOSS · Base, so the style picture "
                           "was skipped")
VIDEO_SHAPES = {"landscape": (864, 480), "portrait": (480, 864)}
VIDEO_FRAMES = {5: 124, 10: 243, 20: 481}
# /video seconds 20 (owner only, user's call 2026-12-07): MiniMaxH3ContextWindows, 124-frame windows, 39 overlap,
# pyramid fuse, every Pika step sampled window by window (sequential_steps 6, carry 5 frames). Tested 2026-12-07
# (OPTIMIZATIONS.md, outputs/ctx20-2026-12-07): ~11 min on the 32 GB card, continuous, no looping (FreeNoise alone
# replays the prompt per window); the prompt's events can all happen in the first ~5 s. Text-to-video only: start/end
# images, style and references aren't tested with windows. Needs ComfyUI after 4fecde519 (2026-12-05).
LONG_SECONDS = 20
LONG_CONTEXT = {"context_length": 124, "context_overlap": 39, "fuse_method": "pyramid", "freenoise": True,
                "split_conds_to_windows": False, "sequential_steps": 6, "carry_frames": 5}
VIDEO_QUALITIES = {
    "normal": "normal (Pika 6 steps, ~2-3 min; default)",
    "high": "high (style only: Pika 12 steps, ~4 min, keeps brushwork)",
}
# /video and /video_ref `lora` option (user's call 2026-11-01; the user's own three H3 LoRAs added 2026-11-07, video
# only): key -> (choice name shown in Discord, make-workflows H3_EXTRA_LORAS key, strength), stacked on Pika;
# mw.pika() picks the fl2va or ref2va file to match the command. Keys are stored in the job log, so keep old ones.
VIDEO_LORAS = {"mystic": ("Mystic XXX V5 (NSFW anatomy)", "mystic", 1.0),
               "mystic-light": ("Mystic XXX V5 light (0.6, closer to Pika)", "mystic", 0.6),
               # tested 2026-11-07 (outputs/h3loras-2026-11-07): all keys load on fl2va and ref2va, no time cost;
               # 1.0 restyles strongly (anime character design / amateur-phone realism / 3D furry-art render),
               # 0.6 is halfway; with reference pictures the references dominate, as with Mystic
               "nsfwanime": ("NSFW Anime H3 V16 (anime NSFW)", "nsfwanime", 1.0),
               "nsfwanime-light": ("NSFW Anime light (0.6, closer to Pika)", "nsfwanime", 0.6),
               "hmrealism": ("HMNSFW Extreme Realism (realistic NSFW)", "hmrealism", 1.0),
               "hmrealism-light": ("HMNSFW Realism light (0.6, closer to Pika)", "hmrealism", 0.6),
               "furry": ("Furry epoch 31 (3D furry-art look)", "furry", 1.0),
               "furry-light": ("Furry light (0.6, closer to Pika)", "furry", 0.6),
               # user's file, tested 2026-12-05 (outputs/loras-2026-12-05/frieren): all keys load, no time cost;
               # Frieren anime TV-series look (flat cel shading, her outfit details), doesn't turn other characters
               # into Frieren; 0.6 looked close to 1.0, so no light variant (user's call: keep the list short)
               "frieren": ("Frieren H3 V1 (Frieren anime look)", "frieren", 1.0),
               # not a LoRA but a whole H3 finetune (user's call 2026-12-12: listed here as "(model)"): runs instead of
               # Pika through make-workflows eros(), 8 steps. One list entry means it can't be stacked with the LoRAs,
               # which degrade it (author). Tested 2026-12-12, outputs/eros-2026-12-12
               "eros": ("10Eros-Max (model): full NSFW model, runs instead of Pika, 8 steps, a bit slower", None, None)}
# /imagine and /edit `lora` option for the Qwen 2.1 models (user's call 2026-11-07): key -> (choice name, make-workflows
# QI21_EXTRA_LORAS key, strength), chained after the few-step LoRAs (or on the 25-step graph at full quality)
# Tested 2026-11-07 (outputs/furrylora-2026-11-07): works on base, redqw21 (split copy) and NoctQ, no time cost; pushes
# toward photo-real humanoid anthro (female leaning), 1.0 gives the fox edit human hair, 0.6 is most of the effect.
# On non-furry prompts it still shifts faces (fisherman came out younger), so it stays opt-in.
# The 4th field is the model family the LoRA works with; on other families it is skipped with a note.
# MOSS (user's call 2026-11-08): rdbt v0.2, trained on MOSS Base, chained before the 4-step LoRA on SFT and
# PornMaster (tested 2026-11-08, outputs/moss-1108): all keys load, no time cost, polished 2.5D anime look,
# sign text survives. Not tested on Kromoss, so the kromoss family skips it.
IMAGE_LORAS = {"furry": ("Furry Enhancer V1.5 (Qwen 2.1: anthro/furry)", "furry", 1.0, "qwen21"),
               "furry-light": ("Furry Enhancer V1.5 light (0.6, keeps more animal)", "furry", 0.6, "qwen21"),
               "rdbt": ("rdbt v0.2 (MOSS SFT/PornMaster: 2.5D anime look)",
                        "rdbt_v0.2_moss_base_lora_ema_ta500.safetensors", 1.0, "moss"),
               # user's file, live 2026-12-10 (outputs/ideogram46-realism-lora-2026-12-10): ai-toolkit LoKr on all 34
               # DiT layers, all keys load, ~1 s per job; softer natural light and skin texture, poster text exact,
               # illustrations drift toward painted; 0.6 keeps the plain-Ideogram layout closer
               "realism": ("Realism Engine V1 (Ideogram 4.6: photo look)",
                           "Realism_Engine_Ideogram_4_6_V1.safetensors", 1.0, "ideogram"),
               "realism-light": ("Realism Engine V1 light (0.6, closer to plain Ideogram)",
                                 "Realism_Engine_Ideogram_4_6_V1.safetensors", 0.6, "ideogram"),
               # siraxe/FUSION_ideogram_4.6 v0.1 (rev 5fdb9f6), live 2026-12-10 (outputs/ideogram46-fusion-lora-2026-12-10):
               # rank-16 LoRA, blends a roughly pasted object into the picture (light, shadows, contact, halo gone),
               # Snapback keeps the rest; 0.6-1.3 look the same. Dark/backlit scenes can recolour or reshape the
               # object unless the prompt names its colour. Edits only, prompt starts with FUSION_PROMPT.
               "fusion": ("FUSION (Ideogram: blends a pasted-in object; name its colour)",
                          "IG46_FUSION_v0.1.safetensors", 1.0, "ideogram")}
LORA_FAMILIES = {"qwen21": "Qwen 2.1", "moss": "MOSS SFT and PornMaster", "ideogram": "Ideogram 4.6"}
EDIT_ONLY_LORAS = {"fusion"}
FUSION_PROMPT = "Blend the object into the image seamlessly"
IMAGINE_LORAS = {k: v for k, v in IMAGE_LORAS.items() if k not in EDIT_ONLY_LORAS}
# /edit runs Qwen 2.1, H3 and Ideogram 4.6, so it lists the Qwen 2.1 and Ideogram LoRAs
EDIT_LORAS = {k: v for k, v in IMAGE_LORAS.items() if v[3] in ("qwen21", "ideogram")}


def fusion_prompt(prompt):
    """FUSION's trigger phrase first, unless the prompt already starts with it."""
    if prompt.lower().startswith(FUSION_PROMPT.lower()):
        return prompt
    return f"{FUSION_PROMPT}, {prompt}" if prompt.strip() else FUSION_PROMPT


def lora_skipped(lora):
    return f"the {lora[0].split(' (')[0]} LoRA only works with {LORA_FAMILIES[lora[3]]} models, so it was skipped"


def _api(g):
    """Drop UI-only keys (titles) so ComfyUI gets a plain API prompt."""
    return {k: {"class_type": n["class_type"], "inputs": n["inputs"]} for k, n in g.items()}


# magic_prompt on /imagine (2026-12-16, on by default; IDEOGRAM-4.6.md "Short mode"): a quick rewrite of short prompts
# on the shared Qwen3-VL-8B (ShortMagicPrompt node, ~3-4 s a job), per family the style that model reads
IMAGE_MAGIC = {"qwen21": "natural", "anima": "tags"}
MAGIC_LONG_WORDS = 60  # a prompt this long is already detailed: left as written
MAGIC_LONG_TAGS = 15


def image_magic_skip(p, pictures=False):
    """Why magic_prompt doesn't apply to these /imagine params, or None. pictures: a character / style picture is
    still waiting to be uploaded (describe() before the run)."""
    family = ALL_MODELS[p["model"]][1]
    if family == "ideogram":
        return "Ideogram 4.6 has its own Magic Prompt model in the `model` list"
    if family not in IMAGE_MAGIC:
        return "it only works with Qwen 2.1 and Anima models so far"
    if p.get("refs"):
        return "edits keep the instruction as written"
    if pictures or p.get("character") or p.get("style"):
        return "with a character or style picture the prompt is just the scene"
    if family == "qwen21" and mw.QI21_RGBA_ASK.search(p["prompt"]):
        return "transparent backgrounds need the exact wording"
    if len(p["prompt"].split()) >= MAGIC_LONG_WORDS or p["prompt"].count(",") + 1 >= MAGIC_LONG_TAGS:
        return "the prompt is already detailed"
    return None


def image_magic(p, pictures=False):
    """The ShortMagicPrompt style for these params, or None (off, or skipped)."""
    if p.get("magic_prompt") is False or not p.get("magic_prompt") or image_magic_skip(p, pictures):
        return None
    return IMAGE_MAGIC[ALL_MODELS[p["model"]][1]]


def moss_pictures(g, p):
    """Put SnapRef Moss (after the LoRAs) into a MOSS graph for the job's character / style pictures. The node reads
    the pictures from ComfyUI's input folder itself. picture_2 to picture_6 belong to the character if there is one."""
    extra = [p[k] for k in EXTRA_PICTURES if p.get(k)]
    chars = [p["character"], *extra] if p.get("character") else []
    styles = ([p["style"]] + ([] if chars else extra)) if p.get("style") and supports_style(p["model"]) else []
    if not chars and not styles:
        return
    head = g["slg" if "slg" in g else "sampler"]["inputs"]  # skip-layer guidance goes after SnapRef, as in its workflow
    style = MOSS_STYLE_STRENGTH.get(p.get("style_fit"), MOSS_STYLE_STRENGTH["strong"]) if styles else 1.0
    inputs = {"model": head["model"], "vae": ["vae", 0], "adapter": SNAPREF_MOSS_ADAPTER,
              # the node's Style mode ignores style_strength, so a style picture alone goes through strength
              "strength": 1.0 if chars else style, "fidelity": 1.0, "style_share": -1.0,
              "character_strength": 1.0, "style_strength": style if chars else 1.0,
              "mode": "Mix" if chars and styles else "Character" if chars else "Style",
              # several character pictures: one person each, or more views of the same one
              "multi_character": len(chars) > 1 and p.get("ref_layout") in ("two", "stitch")}
    if chars and styles:
        inputs["mix_roles"] = ",".join(["char"] * len(chars) + ["style"] * (8 - len(chars)))
    for i, name in enumerate(chars + styles, 1):
        inputs[f"reference_{i}"] = name
    g["snapref"] = {"class_type": "SnapRefMoss", "inputs": inputs}
    head["model"] = ["snapref", 0]


def image(p, anima_prefix=""):
    """p: model, prompt, negative, shape, quality, rating, seed, and for edits refs ([{file, size}], the ComfyUI input
    names and (w, h) of 1-6 pictures), for Anima optionally character (ComfyUI input name of a character picture)
    -> (API graph, note(s) for the user joined with "; ", or None)."""
    _, family, unet = ALL_MODELS[p["model"]]
    prompt, quality, negative = p["prompt"], p["quality"], p.get("negative") or ""
    hires = quality == "hires"
    refs = p.get("refs") or []
    notes = []
    if p.get("character") and not supports_character(p["model"]):  # e.g. the model menu under a result switched away
        notes.append(CHARACTER_SKIPPED)
    if p.get("style") and not supports_style(p["model"]):
        notes.append(STYLE_SKIPPED)
    lora = IMAGE_LORAS.get(p.get("lora"))
    if lora and family != lora[3]:
        notes.append(lora_skipped(lora))
        lora = None
    if lora and p.get("lora") in EDIT_ONLY_LORAS and not refs:
        notes.append(f"the {lora[0].split(' (')[0]} LoRA only works on edits, so it was skipped")
        lora = None
    fusion = lora is not None and p.get("lora") == "fusion"
    if quality in OWNER_QUALITIES and family != "h3image":
        notes.append(f"{quality[:-2]} MP only works with H3 · Image, so this ran at hi-res")
        quality, hires = "hires", True
    if family == "h3image":
        # 2 MP (the bot's H3 size), hi-res 4 MP (the official templates' size), owner 8 / 16 MP; edits in the first
        # picture's aspect (or the shape's), with <Picture 1> scaled to the same megapixels first
        if quality == "full":
            notes.append("H3 · Image is made for 6 steps and has no full mode; hi-res (4 MP) is its slower, more "
                         "detailed option")
        mp = H3IMAGE_MP.get(quality, 2)
        size = refs[0].get("size", (1024, 1024)) if refs else None
        w, h = mw.h3img_size(*(SHAPES[p["shape"]] if p.get("shape") or not refs else size), mp * 1024 * 1024)
        g = mw.h3image(edit=len(refs), prompt=mw.h3img_prompt(prompt, task=False) if refs else prompt,
                       width=w, height=h, ref_mp=mp)
        for i, r in enumerate(refs, 1):
            g[f"img{i}"]["inputs"]["image"] = r["file"]
        if (mw.QI21_RGBA_EDIT if refs else mw.QI21_RGBA_ASK).search(prompt):
            notes.append("H3 can't make transparent backgrounds; pick a Qwen 2.1 model for that")
        if negative:
            notes.append("the negative prompt only works with Anima models and NoctQ at full quality, so it was ignored")
        g["noise"]["inputs"]["noise_seed"] = p["seed"]
        g["save"]["inputs"]["filename_prefix"] = "discord/img"
        return _api(g), "; ".join(notes) or None
    if family == "ideogram":
        # text to image in the shape's aspect at IDEO_MP; edits keep picture 1's size (shrunk to IDEO_EDIT_MP before
        # upload, edit_input_pixels) and take every picture as a reference; Magic Prompt for "ideogram46magic"
        magic = p["model"] == "ideogram46magic"
        if fusion:  # FUSION needs its trigger phrase first, which a Magic Prompt rewrite would drop
            if magic:
                notes.append("FUSION uses its own prompt, so Magic Prompt was skipped")
            magic, prompt = False, fusion_prompt(prompt)
        w, h = mw.h3img_size(*SHAPES[p["shape"]], IDEO_MP.get(quality, 1) * 1024 * 1024) if not refs else (1024, 1024)
        g = mw.ideogram46(edit=len(refs), magic=magic, prompt=prompt, width=w, height=h)
        if lora:  # on the image model only (the encoder / Magic Prompt stay as they are)
            g["lora_x"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
                "model": g["guider"]["inputs"]["model"], "lora_name": lora[1], "strength_model": lora[2]}}
            g["guider"]["inputs"]["model"] = ["lora_x", 0]
        for i, r in enumerate(refs, 1):
            g[f"img{i}"]["inputs"]["image"] = r["file"]
        if (mw.QI21_RGBA_EDIT if refs else mw.QI21_RGBA_ASK).search(prompt):
            notes.append("Ideogram can't make transparent backgrounds; pick a Qwen 2.1 model for that")
        if negative:
            notes.append("the negative prompt only works with Anima models and NoctQ at full quality, so it was ignored")
        for n in g.values():
            for key in ("seed", "noise_seed"):
                if key in n["inputs"]:
                    n["inputs"][key] = p["seed"]
        g["save"]["inputs"]["filename_prefix"] = "discord/img"
        return _api(g), "; ".join(notes) or None
    if family == "h3img":
        # H3 1-frame Ref2VA style transfer (/imagine style: on h3 / h3full), always ~2 MP like the other H3 stills
        # (user's call 2026-12-05): Pika 6-step at fast, Pika 12-step (res_multistep/beta) for full, hi-res, h3full
        # or style_fit=strong (no Base 28-step on the bot)
        if p.get("style") and p["model"] in H3_STYLE_MODELS and not refs:
            if any(p.get(k) for k in EXTRA_PICTURES):
                notes.append("H3 style transfer uses one style picture, so the extra pictures were skipped")
            mode = "pika12" if h3_style_steps(p) == 12 else "pika6"
            w, h = mw.h3img_size(*SHAPES[p["shape"]], mw.H3IMG_PIXELS)
            g = mw.h3_style(mode=mode, still=True, prompt=mw.h3_style_prompt(prompt), width=w, height=h)
            g["img1"]["inputs"]["image"] = p["style"]
            if mw.QI21_RGBA_ASK.search(prompt):
                notes.append("H3 can't make transparent backgrounds; pick a Qwen 2.1 model for that")
            if negative:
                notes.append("the negative prompt only works with Anima models and NoctQ at full quality, so it was ignored")
            g["noise"]["inputs"]["noise_seed"] = p["seed"]
            g["save"]["inputs"]["filename_prefix"] = "discord/img"
            return _api(g), "; ".join(notes) or None
        # h3: fast and hi-res = Pika 6-step, full = 20 steps; h3full: always 20 steps; h3chroma: always Pika 6-step
        # + chroma. ~2 MP (hi-res 3 MP) in the
        # first picture's aspect (edits) or the shape's (text to image; it was tested fine at 1 MP too)
        pixels = mw.H3IMG_HIRES_PIXELS if hires else mw.H3IMG_PIXELS
        size = refs[0].get("size", (1024, 1024)) if refs else None
        w, h = mw.h3img_size(*(SHAPES[p["shape"]] if p.get("shape") or not refs else size), pixels)
        if refs:
            # an edit in another shape (tested 2026-11-01): the reference keeps its aspect, so H3 just redraws the
            # scene on the new canvas; padding the picture doesn't work (H3 keeps the bars). The hint keeps the
            # subject placed like the source and stops new text being invented in the new space
            reshape = (w / h) / (size[0] / size[1])
            if reshape > 1.05 or reshape < 1 / 1.05:
                prompt = prompt.rstrip() + H3IMG_RESHAPE[reshape > 1]
        chroma = p["model"] == "h3chroma"
        if chroma and quality == "full":
            notes.append("H3 · Pika + chroma has no full mode, so it ran the usual 6 steps")
        g = mw.h3img(edit=len(refs), fast=chroma or p["model"] == "h3" and quality != "full",
                     prompt=mw.h3img_prompt(prompt) if refs else prompt, width=w, height=h,
                     chroma=1.0 if chroma else 0.0)
        for i, r in enumerate(refs, 1):
            g[f"img{i}"]["inputs"]["image"] = r["file"]
        if (mw.QI21_RGBA_EDIT if refs else mw.QI21_RGBA_ASK).search(prompt):
            notes.append("H3 can't make transparent backgrounds; pick a Qwen 2.1 model for that")
        if negative:
            notes.append("the negative prompt only works with Anima models and NoctQ at full quality, so it was ignored")
        g["noise"]["inputs"]["noise_seed"] = p["seed"]
        g["save"]["inputs"]["filename_prefix"] = "discord/img"
        return _api(g), "; ".join(notes) or None
    if family == "qwen21":
        # fast and hi-res = official turbo 8-step (Pruna 6-step 2026-10-31, user prefers turbo), QI21_SHORT_FAST for short
        # text-to-image prompts, plus transparency wording when asked for; full = 25 steps without a LoRA
        prompt, fast, route_notes = mw.qwen21_route(prompt, edit=bool(refs))
        notes += route_notes  # keep the LoRA / character skip notes from above
        own_turbo = unet in mw.QI21_OWN_TURBO  # Omni: always its ChatR turbo 8-step (mw.qwen21), no upsampler
        if image_magic(p):  # the rewrite does the upsampler LoRA's job for short prompts
            fast = mw.QI21_DEFAULT_FAST
            notes = [n for n in notes if not n.startswith("short prompt")]
        if quality == "full" or own_turbo:
            notes = [n for n in notes if not n.startswith("short prompt")]
        if quality == "full" and own_turbo:
            notes.append("Qwen 2.1 · Omni runs its own 8-step turbo only, so full quality ran the usual 8 steps")
        # NoctQ full = its author's CFG 3 + negative (then the user's negative works too)
        cfg3 = unet == mw.QI21_NOCTQ and quality == "full"
        g = mw.qwen21(unet, edit=len(refs), turbo=quality != "full", prompt=prompt, fast=fast,
                      cfg=3.0 if cfg3 else 1.0,
                      negative=", ".join(filter(None, [negative, mw.QI21_NOCTQ_NEG])) if cfg3 else "",
                      extra=lora[1:3] if lora else None)
        if cfg3:
            negative = ""  # used, so no "ignored" note below
        for i, r in enumerate(refs, 1):
            g[f"img{i}"]["inputs"]["image"] = r["file"]
        if refs and hires:
            g["cond"]["inputs"]["resolution"] = 1536  # edits take their size from the first picture at this area
            if own_turbo:  # ChatR's schedule depends on the output's area (text-to-image: set with the latent below)
                g["sigmas"]["inputs"]["sigmas"] = mw.qi21_chatr_sigmas(1536, 1536)
    elif family == "anima":
        # without a rating tag the finetunes drift NSFW even on harmless prompts, so always send one
        if p.get("rating") and not re.search(r"\b(safe|general|sensitive|questionable|nsfw|explicit)\b", prompt, re.I):
            prompt = f"{p['rating']}, {prompt}"
        if anima_prefix and not re.search(r"masterpiece|score_\d", prompt, re.I):
            prompt = anima_prefix + prompt
        if quality == "full":
            g = mw.image_graph(unet, *ANIMA, prompt, ", ".join(filter(None, [negative, mw.ANIMA_NEG])),
                               30, 4.5, "er_sde")
        else:
            g = mw.image_graph(unet, *ANIMA, prompt, "", 14, 1.0, "euler",
                               lora=("anima-turbo-lora-v0.2.safetensors", 0.6), hires=(18, 0.35) if hires else None)
        if p.get("character") or p.get("style"):
            # the adapter wraps the model (after the turbo LoRA) for every sampler, the hi-res pass included
            if p.get("character") and p.get("style"):
                notes.append(CHAR_AND_STYLE_CONFLICT)
            key = "character" if p.get("character") else "style"
            adapter = (p.get("char_adapter") or CHARACTER_ADAPTER) if key == "character" else "style"
            extra = [p[k] for k in EXTRA_PICTURES if p.get(k)]
            if len(extra) > 2:
                notes.append(ANIMA_PICTURES_MAX)
                extra = extra[:2]
            layout = p.get("ref_layout") or "separate"
            two = key == "character" and layout == "two" and bool(extra)
            if two and len(extra) > 1:  # v3 reads two characters at most: three go side by side
                notes.append(TWO_MAX)
                two, layout, adapter = False, "stitch", SNAPREF_STITCH_ADAPTER
            elif two:
                if adapter != SNAPREF_TWO_ADAPTER:
                    notes.append(TWO_NEEDS_V3)
                adapter, layout = SNAPREF_TWO_ADAPTER, "separate"
            elif layout == "two":   # one picture: nothing to tell apart
                layout = "separate"
            guidance = None
            style_file = SNAPREF_STYLE_ADAPTER
            if adapter == "style" and p.get("style_fit") == "light":
                style_file = SNAPREF_ADAPTERS["snapref3"]
            if adapter == "style":
                guidance = p.get("style_guidance") or (
                    STYLE_GUIDANCE.get(quality, STYLE_GUIDANCE["fast"]) if p.get("style_fit") == "strong" else None)
            g["refimg"] = {"class_type": "LoadImage", "inputs": {"image": p[key]}}
            for i, name in enumerate(extra, 2):
                g[f"refimg{i}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
            if adapter in SNAPREF_ADAPTERS or adapter == "style":
                g["snapref"] = {"class_type": "SnapRef", "inputs": {
                    "model": g["sampler"]["inputs"]["model"], "clip": ["clip", 0], "vae": ["vae", 0],
                    "image": ["refimg", 0],
                    "adapter": style_file if adapter == "style" else SNAPREF_ADAPTERS[adapter],
                    "mode": "style" if adapter == "style" else p.get("char_mode") or "cs",
                    "ref_in_uncond": False, "ref_megapixels": 1.0,
                    "strength": float(p["ref_strength"] if p.get("ref_strength") is not None
                                      else STYLE_STRENGTH if adapter == "style" else 0.0),
                    # style_fit strong: separate reference guidance (one extra model call per step), style only
                    "ref_caption": "", "ref_guidance_on": bool(guidance), "ref_guidance": float(guidance or 4.5),
                    "correction": "apg", "ref_end": 1.0,
                    # extra pictures: more views of the same character / more pictures in the same style, each
                    # encoded on its own; "stitch" (two different characters) puts them side by side in one
                    "multi_layout": layout,
                    # two different characters (v3 two-character branch): image + image_2, one each. Only set when on,
                    # so the graph also runs on a pre-v3 node
                    **({"two_characters": True} if two else {}),
                    **{f"image_{i}": [f"refimg{i}", 0] for i in range(2, len(extra) + 2)}}}
            else:
                if extra:
                    notes.append("the old Ref Adapter takes one picture, so the extra pictures were skipped")
                g["snapref"] = {"class_type": "AnimaRefAdapter", "inputs": {
                    "model": g["sampler"]["inputs"]["model"], "vae": ["vae", 0], "image": ["refimg", 0],
                    "lora_name": ANIMA_REF_ADAPTER, "ref_guidance": 4.5 if quality == "full" else 1.0,
                    "correction": "apg"}}
            for k in ("sampler", "sampler_hr"):
                if k in g:
                    g[k]["inputs"]["model"] = ["snapref", 0]
    elif family == "krea":
        g = mw.image_graph(unet, *KREA, prompt, "", 8, 1.0, "er_sde", hires=(8, 0.3, "pixel") if hires else None)
    elif moss_full(p):  # SnapRef Moss's own recipe: 28 steps, CFG 4, skip-layer guidance
        g = mw.image_graph(unet, *MOSS, prompt, ", ".join(filter(None, [negative, MOSS_NEG])), 28, 4.0, "euler",
                           slg="22")
        g["slg"]["inputs"]["end_percent"] = 1.0
        negative = ""  # used, so no "ignored" note below
        if lora:
            g["lora_x"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
                "model": ["unet", 0], "lora_name": lora[1], "strength_model": lora[2]}}
            g["slg"]["inputs"]["model"] = ["lora_x", 0]
    elif family == "moss":
        g = mw.image_graph(unet, *MOSS, prompt, "", 4, 1.0, "euler",
                           lora=("moss_image_sft_4step_v2.0.safetensors", 1.0))
        if lora:  # style LoRA first, then the 4-step LoRA (the tested order)
            g["lora_x"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
                "model": ["unet", 0], "lora_name": lora[1], "strength_model": lora[2]}}
            g["lora"]["inputs"]["model"] = ["lora_x", 0]
    else:
        g = mw.image_graph(unet, *MOSS, prompt, "", 8, 1.0, "euler",
                           lora=("kromoss_8step_dmd2_lora.safetensors", 1.0))
    if family in MOSS_FAMILIES:
        moss_pictures(g, p)
    if hires and family in ("moss", "kromoss"):
        notes.append("MOSS models have no hi-res mode, so this is the standard render")
    elif negative and not (family == "anima" and quality == "full"):
        notes.append("the negative prompt only works with Anima models and NoctQ at full quality, so it was ignored")
    if "latent" in g:
        w, h = SHAPES[p["shape"]]
        if hires and family == "qwen21":  # Qwen 2.1 renders 2K natively, so hi-res is just a bigger canvas
            w, h = round(w * 1.5 / 16) * 16, round(h * 1.5 / 16) * 16
        g["latent"]["inputs"].update(width=w, height=h)
        if family == "qwen21" and unet in mw.QI21_OWN_TURBO:
            g["sigmas"]["inputs"]["sigmas"] = mw.qi21_chatr_sigmas(w, h)
    magic = image_magic(p)
    if magic:  # setup/ideogram_magic_fast ShortMagicPrompt rewrites the user's words; the bot's own additions stay
        g["magic"] = {"class_type": "ShortMagicPrompt", "inputs": {"prompt": p["prompt"], "style": magic,
                                                                   "seed": p["seed"]}}
        if family == "qwen21":
            g["cond"]["inputs"]["prompt"] = ["magic", 0]
        else:  # Anima: rating and quality tags in front, as for a prompt as written
            prefix = prompt[:len(prompt) - len(p["prompt"])] if prompt.endswith(p["prompt"]) else ""
            g["magic_text"] = {"class_type": "StringConcatenate", "inputs": {
                "string_a": prefix, "string_b": ["magic", 0], "delimiter": ""}}
            g["pos"]["inputs"]["text"] = ["magic_text", 0]
    if "sampler" in g and g["sampler"].get("inputs", {}).get("cfg") == 1.0 \
            and g.get("neg", {}).get("class_type") == "CLIPTextEncode":
        # CFG 1 ignores negative: skip running the text encoder (e.g. 9B MOSS / 4B Krea) a second time after switches
        g["neg"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["pos", 0]}}
    for n in g.values():
        for key in ("seed", "noise_seed"):
            if key in n["inputs"]:
                n["inputs"][key] = p["seed"]
    g["save"]["inputs"]["filename_prefix"] = "discord/img"
    return _api(g), "; ".join(notes) or None


H3_WRITTEN = re.compile(r"integrated_multimodal_description|overall_soundscape|detailed_description|\[Shot \d|"
                        r"aligns with|fully referenced|subject[_ ]definitions?\s*:|<Subject \d", re.I)  # already in H3's own format: Magic Prompt leaves it alone


def h3_align(p, last_shot="[Shot 1]"):
    """The H3/Pika guides want a start/end-image prompt to open with a line saying where each picture sits in the
    clip (the text encoder only labels them <Picture 1>, <Picture 2>). "" without such images."""
    first, last = p.get("first_frame"), p.get("last_frame")
    if p.get("refs") or not (first or last):
        return ""
    end = f"{VIDEO_FRAMES[p['seconds']] / 24:.2f}"  # 24 fps
    if first and last:
        return ("How the reference pictures align with the target video — <Picture 1> (from [Shot 1]) aligns with "
                f"the 0.00-second mark of the target video; <Picture 2> (from {last_shot}) aligns with the {end}-second "
                "mark of the target video.")
    if first:
        return "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
    return (f"How the reference pictures align with the target video — <Picture 1> (from {last_shot}) aligns with "
            f"the {end}-second mark of the target video.")


def h3_prompt(p):
    """The prompt with its picture line, unless the user wrote one."""
    line = h3_align(p)
    if not line or re.search(r"aligns with|fully referenced", p["prompt"], re.I):
        return p["prompt"]
    return f"{line}\n\n{p['prompt']}"


def video_magic(p):
    """Whether magic_prompt applies: not with a style (own format) or a reference video (the rewriter would have to
    watch it), and not on a prompt that is already in H3's format."""
    return bool(p.get("magic_prompt")) and not magic_skip(p)


def magic_skip(p):
    """Why magic_prompt can't be used on these params, for the Queued reply, or None."""
    kinds = [r["kind"] for r in p.get("refs") or []]
    if p.get("style"):
        return "it doesn't work with `style`"
    if "video" in kinds:
        return "it doesn't work with a reference video"
    if kinds and "image" not in kinds:
        return "it needs at least one reference picture"
    if kinds and re.search(r"\bstyle\s+(?:of|from|like|as|in)\s+(?:the\s+)?<?(?:picture|image|photo|ref)", p["prompt"], re.I):
        return "to copy a picture's art style, add it as `style`"  # tested 2026-12-12: the rewrite turned it into a character
    if H3_WRITTEN.search(p["prompt"]):
        return "your prompt is already in H3's format"
    return None


def ref_names(p):
    """The prompt with "ref2" and "picture 2" written as the labels H3 knows the references by (magic_prompt only)."""
    label = {r.get("slot"): name.split(" (")[0] for r, name in zip(p["refs"], ref_labels(p["refs"]))}
    text = re.sub(r"\bref(?:erence)?\s?([1-5])\b", lambda m: label.get(int(m.group(1)), m.group(0)), p["prompt"], flags=re.I)
    n = sum(r["kind"] == "image" for r in p["refs"])
    return re.sub(r"(?<!<)\b(?:picture|image|photo)\s?([1-5])\b(?!>)",
                  lambda m: f"<Picture {m.group(1)}>" if int(m.group(1)) <= n else m.group(0), text, flags=re.I)


def video_eros(p):
    """Whether the job runs on the 10Eros-Max model instead of Pika. Not with a style: the Style Transfer LoRA was only
    tested on Pika (the bot says so in its Queued reply)."""
    return p.get("lora") == "eros" and not p.get("style")


def video(p):
    """p: prompt, seconds, shape, seed, lora (a VIDEO_LORAS key or None), quality ('normal' = 6 steps or
    'high' = 12 steps res_multistep/beta), style (True if refs[0] is a style reference for Ashmotv H3 Style
    Transfer LoRA), and either first_frame / last_frame (ComfyUI input names or None) or refs
    ([{kind: image|video|audio, file, sound}], sound = WAV of a reference video's soundtrack), magic_prompt (rewrite
    the prompt first, see video_magic) -> API graph
    (Pika H3 Flex; jobs logged with the old H3 8-step get Pika too, the 8-step LoRA is gone)."""
    refs = p.get("refs")
    high = p.get("quality") == "high" and p.get("style")  # 12 steps is a style-transfer option only (user, 2026-12-05)
    eros = video_eros(p)
    extra = VIDEO_LORAS[p["lora"]][1:] if p.get("lora") in VIDEO_LORAS and p["lora"] != "eros" else None
    w, h = VIDEO_SHAPES[p["shape"]]
    if p.get("style"):
        mode = "pika12" if high else "pika6"
        style_tag = "<Video 1>" if (refs and refs[0]["kind"] == "video") else "<Picture 1>"
        g = mw.h3_style(mode=mode, still=False, prompt=mw.h3_style_prompt(p["prompt"], tag=style_tag),
                        width=w, height=h, length=VIDEO_FRAMES[p["seconds"]], extra=extra)
        del g["img1"], g["cond"]["inputs"]["ref_images.ref_image_0"]
    else:
        g = mw.eros(ref=bool(refs)) if eros else mw.pika(ref=bool(refs), extra=extra)
        if refs:
            del g["img1"], g["cond"]["inputs"]["ref_images.ref_image_0"]
        g["cond"]["inputs"].update(prompt=h3_prompt(p), width=w, height=h, length=VIDEO_FRAMES[p["seconds"]])
    if VIDEO_FRAMES[p["seconds"]] > LONG_CONTEXT["context_length"] * 2:  # longer than 10 s: context windows
        g["ctx"] = {"class_type": "MiniMaxH3ContextWindows",
                    "inputs": {"model": g["guider"]["inputs"]["model"], **LONG_CONTEXT}}
        if eros:  # every step window by window, as with Pika's 6
            g["ctx"]["inputs"]["sequential_steps"] = g["sched"]["inputs"]["steps"]
        g["guider"]["inputs"]["model"] = ["ctx", 0]
    g["noise"]["inputs"]["noise_seed"] = p["seed"]
    g["save"]["inputs"]["filename_prefix"] = "discord/video"
    for key in ("first", "last"):
        if p.get(f"{key}_frame"):
            # the H3 node stretches the first frame to the canvas; crop to the video's aspect first instead
            g[key] = {"class_type": "LoadImage", "inputs": {"image": p[f"{key}_frame"]}}
            g[f"{key}_fit"] = {"class_type": "ImageScale", "inputs": {
                "image": [key, 0], "upscale_method": "lanczos", "width": w, "height": h, "crop": "center"}}
            g["cond"]["inputs"][f"{key}_frame"] = [f"{key}_fit", 0]
    if video_magic(p):  # setup/ideogram_magic_fast H3MagicPrompt; it sees the pictures as H3 gets them
        g["magic"] = {"class_type": "H3MagicPrompt", "inputs": {
            "prompt": p["prompt"], "seconds": p["seconds"], "width": w, "height": h, "seed": p["seed"],
            "align": h3_align(p, "[Shot LAST]"),
            **{f"{key}_frame": [f"{key}_fit", 0] for key in ("first", "last") if p.get(f"{key}_frame")}}}
        g["cond"]["inputs"]["prompt"] = ["magic", 0]
        if refs:  # the pictures in <Picture N> order, uncropped; sounds only as a number, it can't hear them
            pics = [i for i, r in enumerate(refs) if r["kind"] == "image"]
            g["magic"]["inputs"].update(prompt=ref_names(p), sounds=sum(r["kind"] == "audio" for r in refs),
                                        **{f"picture_{n}": [f"ref{i}", 0] for n, i in enumerate(pics, 1)})
    count = {"image": 0, "video": 0, "audio": 0}
    for i, r in enumerate(refs or []):
        k, n = r["kind"], count[r["kind"]]
        count[k] += 1
        if k == "image":
            g[f"ref{i}"] = {"class_type": "LoadImage", "inputs": {"image": r["file"]}}
            g["cond"]["inputs"][f"ref_images.ref_image_{n}"] = [f"ref{i}", 0]
        elif k == "video":
            g[f"ref{i}"] = {"class_type": "LoadVideo", "inputs": {"file": r["file"]}}
            g[f"ref{i}_frames"] = {"class_type": "GetVideoComponents", "inputs": {"video": [f"ref{i}", 0]}}
            g["cond"]["inputs"][f"ref_videos.ref_video_{n}"] = [f"ref{i}_frames", 0]
            if r.get("sound"):
                g[f"ref{i}_sound"] = {"class_type": "LoadAudio", "inputs": {"audio": r["sound"]}}
                g["cond"]["inputs"][f"ref_video_audios.ref_video_audio_{n}"] = [f"ref{i}_sound", 0]
        else:
            g[f"ref{i}"] = {"class_type": "LoadAudio", "inputs": {"audio": r["file"]}}
            g["cond"]["inputs"][f"ref_audios.ref_audio_{n}"] = [f"ref{i}", 0]
    return _api(g)


# /song (YuE2-3B + SheetSage2 cover mode on the 16 GB V100, ~8.4-9.6 GB VRAM). Sampling = the FTW-4.6B card's
# preset since 2026-12-10 (make-workflows YUE2_*): 45 s song = ~56 s direct / ~70 s cover / ~77-94 s full ABC
SONG_PLANS = {
    "full": "full (default: plans melody + chords first; best structure, slower)",
    "melody": "melody (melody-only plan; freer instruments, default for covers)",
    "off": "off (direct, skips ABC planning; ~2x faster)",
}
SONG_SECONDS = {
    45: "45 seconds (short preview, ~1-2 min)",
    90: "90 seconds (~2-3 min)",
    120: "120 seconds (default, ~3-4 min; stops early when lyrics end)",
    180: "180 seconds (~4-6 min)",
    240: "240 seconds (long song, ~5-7 min)",
}
_SECTION_TAG = re.compile(r"\s*(\[(?:Intro|Verse|Pre-?Chorus|Chorus|Bridge|Outro|Hook|Solo|Instrumental|Interlude|Refrain|Break)[^\]]*\])\s*", re.I)


def format_lyrics(text):
    """Turn single-line slash-command lyrics into clean multi-line lyrics for YuE2."""
    if not text:
        return ""
    text = text.replace("\\n", "\n").strip()
    if not text:
        return ""
    # put [Verse], [Chorus], etc. on their own lines even when typed inline on mobile
    text = _SECTION_TAG.sub(r"\n\n\1\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def song(p):
    """p: prompt (style), lyrics, plan ('full'|'melody'|'off'), seconds (max duration), seed, optional cover
    (ComfyUI input filename of a reference song for SheetSage2) -> (API graph, note or None)."""
    notes = []
    cover = p.get("cover")
    plan = p.get("plan") or ("melody" if cover else "full")
    if cover and plan == "off":
        plan = "melody"
        notes.append("covers transcribe the reference song via SheetSage2, so plan was switched from off to melody")
    lyrics = format_lyrics(p.get("lyrics") or "")
    if not lyrics:
        lyrics = "[Instrumental]"
    g = mw.yue2(style=p["prompt"], lyrics=lyrics, plan=plan, max_duration=float(p.get("seconds", 120)),
                cover=cover, audio_format="mp3")
    for n in g.values():
        if "seed" in n["inputs"]:
            n["inputs"]["seed"] = p["seed"]
    g["save"]["inputs"]["filename_prefix"] = "discord/song"
    return _api(g), "; ".join(notes) or None


def ref_labels(refs):
    """The names the H3 text encoder gives the references, in the order it numbers them: all pictures first, then
    each video (its soundtrack is the <Audio> just before it), then standalone audio. -> label per ref, same order."""
    labels, n = [None] * len(refs), {"Picture": 0, "Video": 0, "Audio": 0}

    def next_(kind):
        n[kind] += 1
        return f"<{kind} {n[kind]}>"

    for i, r in enumerate(refs):
        if r["kind"] == "image":
            labels[i] = next_("Picture")
    for i, r in enumerate(refs):
        if r["kind"] == "video":
            sound = next_("Audio") if r.get("sound") else None
            labels[i] = next_("Video") + (f" (its sound: {sound})" if sound else "")
    for i, r in enumerate(refs):
        if r["kind"] == "audio":
            labels[i] = next_("Audio")
    return labels
