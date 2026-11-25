"""Let MiniMax H3 render a SINGLE frame, without patching ComfyUI's own source.

H3 edits images by rendering one frame of R2V (see ~/h3edit). ComfyUI floors that in two
places -- `min=5` on the length widget, and align_frame_count(), which snaps anything below 5
back up to 5 -- so a naive `length=1` silently renders 5 frames.

This used to be a patch applied to comfy_extras/nodes_minimax_h3.py, which every `git pull`
silently reverted. Rebinding the three module-level functions from a custom node instead means
the repo working tree stays clean and there is nothing for a pull to undo. The functions are
looked up on the module at call time, so rebinding after import takes effect.

FIX 2026-11-11 (v100 project, setup/h3_single_frame): ComfyUI loads its comfy_extras node files
with load_custom_node(), which registers each one under its FILE PATH as the module name
("/home/.../comfy_extras/nodes_minimax_h3"). `from comfy_extras import nodes_minimax_h3` below
imports a second copy under the package name, so the original version of this file only ever
patched that unused copy and H3 kept rendering 5 frames (2 latent frames). Now every loaded copy
of that file is patched, found by its __file__ in sys.modules (the builtin extras load before
custom nodes, so the registered copy is already there).

Registers H3SingleFrameEnabled purely as a liveness marker: `/object_info/H3SingleFrameEnabled`
returning 200 proves this file ran in the RUNNING process (it doesn't prove the patch reached the
registered module; the startup line below says how many copies were patched).
"""
import os
import sys

from comfy_extras import nodes_minimax_h3 as h3

_FPS = 24
_AUDIO_LATENT_FPS = 40


def align_frame_count(n):
    if n <= 1:
        return 1
    while n % 17 != 5:
        n += 1
    return n


def video_latent_t(frame_count):
    if frame_count <= 1:
        return 1
    return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2


def temporal_shape(length):
    frame_count = align_frame_count(max(1, length))
    duration = frame_count / _FPS
    return frame_count, video_latent_t(frame_count), round(duration * _AUDIO_LATENT_FPS)


_target = os.path.realpath(h3.__file__)
_copies = [m for m in list(sys.modules.values())
           if getattr(m, "__file__", None) and os.path.realpath(m.__file__) == _target]
for _m in _copies:
    _m.align_frame_count = align_frame_count
    _m.video_latent_t = video_latent_t
    _m.temporal_shape = temporal_shape

# NOT patched: the `min=5` on the length widget. ComfyUI range-validates LITERAL widget values
# at /prompt ("Value 1 smaller than min of 5") but only type-checks LINKED inputs -- so the
# shipped graph feeds length from a PrimitiveInt(1) via a link, and no schema change is needed.
print(f"[h3_single_frame] one-frame H3 enabled in {len(_copies)} module copies: "
      f"{', '.join(m.__name__ for m in _copies)}")


class H3SingleFrameEnabled:
    """Liveness marker for h3edit --doctor. Not for use in a graph."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ()
    FUNCTION = "noop"
    CATEGORY = "MiniMaxH3"

    def noop(self):
        return ()


NODE_CLASS_MAPPINGS = {"H3SingleFrameEnabled": H3SingleFrameEnabled}
NODE_DISPLAY_NAME_MAPPINGS = {"H3SingleFrameEnabled": "H3 single-frame patch active"}
