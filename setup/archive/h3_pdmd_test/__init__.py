"""Test-only nodes for the pDMD 2-step + Open-H3-Regenerate-2K detail pass on H3 stills (2026-11-07,
setup/pdmd-test.py). Not used by the bot.

H3SplitQKVLoraLoader: a LoRA whose attention is split into to_q / to_k / to_v (diffusers layout, e.g. the
  Regenerate-2K refiner after setup/convert-regen-lora.py). ComfyUI's H3 checkpoint fuses them into qkv_proj, so
  q/k/v patch thirds of that weight (ModelPatcher offsets); every other module goes through ComfyUI's own key map.
H3StillLatentFromImage: VAE-encodes an image (resized to width x height) into a one-frame H3 AV latent, the init
  for a partial-denoise refine (SamplerCustomAdvanced then starts from sigma0 * noise + (1 - sigma0) * image).
  Needs the h3_single_frame node (one-frame temporal shape).
"""
import logging

import torch

import comfy.lora
import comfy.model_management
import comfy.nested_tensor
import comfy.utils
import folder_paths
from comfy_extras import nodes_minimax_h3 as h3


class H3SplitQKVLoraLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "lora_name": (folder_paths.get_filename_list("loras"),),
            "strength_model": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "loaders/test"

    def load(self, model, lora_name, strength_model):
        lora = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("loras", lora_name), safe_load=True)
        key_map = comfy.lora.model_lora_keys_unet(model.model, {})
        sd = model.model.state_dict()
        for k in sd:
            if k.startswith("diffusion_model.") and k.endswith(".attn.qkv_proj.weight"):
                base = k[len("diffusion_model."):-len(".qkv_proj.weight")]
                n = sd[k].shape[0] // 3
                for i, part in enumerate(("to_q", "to_k", "to_v")):
                    key_map[f"{base}.{part}"] = (k, (0, i * n, n))
        loaded = comfy.lora.load_lora(lora, key_map)
        m = model.clone()
        done = m.add_patches(loaded, strength_model)
        logging.info("[h3_pdmd_test] %s: %d of %d patches applied", lora_name, len(done), len(loaded))
        return (m,)


class H3StillLatentFromImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "vae": ("VAE",),
            "image": ("IMAGE",),
            "width": ("INT", {"default": 2048, "min": 32, "max": 16384, "step": 32}),
            "height": ("INT", {"default": 2048, "min": 32, "max": 16384, "step": 32}),
        }}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "encode"
    CATEGORY = "latent/test"

    def encode(self, vae, image, width, height):
        img = comfy.utils.common_upscale(image[:1, :, :, :3].movedim(-1, 1), width, height, "lanczos", "disabled")
        z = vae.encode(img.movedim(1, -1).clamp(0, 1))
        if z.ndim == 4:
            z = z.unsqueeze(2)
        _, latent_t, audio_t = h3.temporal_shape(1)
        z = z[:, :, :latent_t].to(comfy.model_management.intermediate_device())
        if z.shape[1] != 24 or z.shape[-2:] != (height // 16, width // 16):
            raise ValueError(f"unexpected H3 latent shape {tuple(z.shape)} for {width}x{height}")
        audio = torch.zeros([1, 32, 2, audio_t], device=z.device)
        return ({"samples": comfy.nested_tensor.NestedTensor((z, audio))},)


NODE_CLASS_MAPPINGS = {"H3SplitQKVLoraLoader": H3SplitQKVLoraLoader, "H3StillLatentFromImage": H3StillLatentFromImage}
NODE_DISPLAY_NAME_MAPPINGS = {"H3SplitQKVLoraLoader": "H3 LoRA loader (split q/k/v, test)",
                              "H3StillLatentFromImage": "H3 still latent from image (test)"}
