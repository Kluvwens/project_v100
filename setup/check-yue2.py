"""Run in a separate ComfyUI venv process on an idle, locked GPU, with ComfyUI as cwd.

Only the text encoder is loaded. A short context moves the chunk boundary to eight
tokens. Tying the output logits in two cases makes greedy sampling choose MUSIC_END
exactly when allowed. No model files are written.
"""
import importlib.util
from pathlib import Path
import sys
from unittest.mock import patch


def check():
    root = Path.cwd()
    sys.path.insert(0, str(root))
    import torch
    import comfy.sd
    import comfy.text_encoders.yue2 as yue

    spec = importlib.util.spec_from_file_location("check_yue", root / "custom_nodes/v100_fp16/yue2_fast.py")
    fast = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fast)
    dtype = torch.float16
    stock = yue.YuE2TEModel._acoustic_conditioning
    fast.install(enable_dit=False)
    with torch.inference_mode():
        clip = comfy.sd.load_checkpoint_guess_config(
            "models/checkpoints/yue2_3b_fp16.safetensors", output_model=False, output_vae=False,
            output_clip=True, te_model_options={"dtype": dtype}, disable_dynamic=True,
        )[1]
        comfy.model_management.load_models_gpu([clip.patcher])
        te = next(m for m in clip.cond_stage_model.modules() if isinstance(m, yue.YuE2TEModel))
        te.execution_device = torch.device("cuda:0")
        assert fast._config_compatible(te.config)
        prefix = [yue.EOD, 123, 456, yue.ABC_START, yue.ABC_END, yue.MUSIC_START]
        negative = [yue.EOD, yue.MUSIC_START]
        te.config.max_position_embeddings = len(prefix) + 3 + 2 * 8
        pin = fast._pin_module_weight

        def tied_head(stack, mod, device, dtype):
            weight = pin(stack, mod, device, dtype)
            return torch.zeros_like(weight) if mod is te.model.lm_head else weight

        for scale in (1.0, 2.0):
            for n, early in ((8, False), (9, False), (8, True), (9, True)):
                with patch.object(fast, "_pin_module_weight", tied_head if early else pin):
                    tokens, truncated = te._generate(
                        prefix, 42, n + (3 if early else 0), "semantic", dtype,
                        negative=negative if scale != 1 else None, cfg_scale=scale,
                        min_tokens=n, temperature=0., top_k=20, top_p=.95,
                        repetition_penalty=1., penalty_window=50,
                    )
                cached = getattr(te, "_v100_cached_acoustic", None) is not None
                assert len(tokens) == n and truncated != early and cached == (n == 8)
                out, chunks = te._acoustic_conditioning(prefix, tokens, dtype)
                assert te._v100_cached_acoustic is None
                ref, reference_chunks = stock(te, prefix, tokens, dtype)
                assert out.shape == ref.shape and chunks == reference_chunks
                assert len(chunks) == (1 if n == 8 else 2)
                error = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
                print(f"Check cfg={scale:g} tokens={n} early={early} cached={cached} relative RMS={error:.6g}")
                assert error < 0.01


if __name__ == "__main__":
    check()
