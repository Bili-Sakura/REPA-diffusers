#!/usr/bin/env python3
# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from _bootstrap import load_extensions

load_extensions(REPO_ROOT)

try:
    from safetensors.torch import load_file as safe_load_file
    from safetensors.torch import save_file as safe_save_file
except Exception:
    safe_load_file = None
    safe_save_file = None

from diffusers.models.transformers.transformer_sit import SIT_MODEL_PRESETS, SiTTransformer2DModel


LEGACY_MODEL_ALIASES = {
    "sit-xl/2": "sit-xl/2",
    "sit-l/2": "sit-l/2",
    "sit-b/2": "sit-b/2",
    "sit-s/2": "sit-s/2",
    "SiT-XL/2": "sit-xl/2",
    "SiT-L/2": "sit-l/2",
    "SiT-B/2": "sit-b/2",
    "SiT-S/2": "sit-s/2",
}


def _load_state_dict(checkpoint_path: str) -> Dict[str, torch.Tensor]:
    if checkpoint_path.endswith(".safetensors"):
        if safe_load_file is None:
            raise ImportError("Install safetensors to convert .safetensors checkpoints.")
        state_dict = safe_load_file(checkpoint_path, device="cpu")
    else:
        try:
            state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        except TypeError:
            state_dict = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(state_dict, dict):
            for key in ("state_dict", "model", "module", "ema"):
                if key in state_dict and isinstance(state_dict[key], dict):
                    state_dict = state_dict[key]
                    break
    return _clean_state_dict(state_dict)


def _clean_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    cleaned = {}
    prefixes = ("model.", "module.", "transformer.")
    for key, value in state_dict.items():
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix) :]
        cleaned[key] = value
    return cleaned


def _remap_legacy_decoder_blocks(state_dict: Dict[str, torch.Tensor], encoder_depth: int) -> Dict[str, torch.Tensor]:
    remapped = {}
    for key, value in state_dict.items():
        if "decoder_blocks" in key:
            parts = key.split(".")
            new_idx = int(parts[1]) + encoder_depth
            parts[0] = "blocks"
            parts[1] = str(new_idx)
            remapped[".".join(parts)] = value
        else:
            remapped[key] = value
    return remapped


def _save_config(output_dir: Path, config: Dict[str, Any]):
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "config.json", "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _save_weights(output_dir: Path, state_dict: Dict[str, torch.Tensor], safe_serialization: bool):
    output_dir.mkdir(parents=True, exist_ok=True)
    if safe_serialization:
        if safe_save_file is None:
            raise ImportError("Install safetensors or pass --no-safe-serialization.")
        safe_save_file(state_dict, str(output_dir / "diffusion_pytorch_model.safetensors"), metadata={"format": "pt"})
    else:
        torch.save(state_dict, output_dir / "diffusion_pytorch_model.bin")


def _write_model_index(output_dir: Path, vae: str):
    model_index = {
        "_class_name": "REPAPipeline",
        "_diffusers_version": "0.30.1",
        "scheduler": ["diffusers", "REPAFlowMatchScheduler"],
        "transformer": ["diffusers", "SiTTransformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
    }
    with open(output_dir / "model_index.json", "w", encoding="utf-8") as handle:
        json.dump(model_index, handle, indent=2, sort_keys=True)
        handle.write("\n")
    with open(output_dir / "vae_pretrained_model_name_or_path.txt", "w", encoding="utf-8") as handle:
        handle.write(vae + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Convert original REPA / SiT checkpoints to a Diffusers pipeline directory.")
    parser.add_argument("--checkpoint", required=True, help="Path to a REPA .pt/.bin/.safetensors checkpoint.")
    parser.add_argument("--output", required=True, help="Output Diffusers model directory.")
    parser.add_argument("--model-size", choices=sorted(SIT_MODEL_PRESETS.keys()), default="sit-xl/2")
    parser.add_argument("--legacy", action="store_true", help="Remap decoder_blocks.* keys from legacy checkpoints.")
    parser.add_argument("--encoder-depth", type=int, default=8)
    parser.add_argument("--z-dims", default="768", help="Comma-separated projector output dims.")
    parser.add_argument("--input-size", type=int, default=32, help="Latent grid size (resolution // 8).")
    parser.add_argument("--in-channels", type=int, default=4)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--class-dropout-prob", type=float, default=0.1)
    parser.add_argument("--projector-dim", type=int, default=2048)
    parser.add_argument("--qk-norm", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--vae", default="stabilityai/sd-vae-ft-ema")
    parser.add_argument("--mode", choices=["ode", "sde"], default="sde")
    parser.add_argument("--path-type", choices=["linear", "cosine"], default="linear")
    parser.add_argument("--heun", action="store_true")
    parser.add_argument("--safe-serialization", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--check-load", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output)
    transformer_dir = output_dir / "transformer"
    scheduler_dir = output_dir / "scheduler"

    state_dict = _load_state_dict(args.checkpoint)
    if args.legacy:
        state_dict = _remap_legacy_decoder_blocks(state_dict, args.encoder_depth)

    z_dims = [int(value) for value in args.z_dims.split(",") if value]
    preset_key = LEGACY_MODEL_ALIASES.get(args.model_size, args.model_size.lower())
    config = {
        "input_size": args.input_size,
        "in_channels": args.in_channels,
        "class_dropout_prob": args.class_dropout_prob,
        "num_classes": args.num_classes,
        "encoder_depth": args.encoder_depth,
        "projector_dim": args.projector_dim,
        "z_dims": z_dims,
        "qk_norm": args.qk_norm,
        **SIT_MODEL_PRESETS[preset_key],
    }

    if args.check_load:
        model = SiTTransformer2DModel(**config)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            print("Missing keys:", missing)
            print("Unexpected keys:", unexpected)
            raise SystemExit(1)

    _save_config(transformer_dir, {"_class_name": "SiTTransformer2DModel", **config})
    _save_weights(transformer_dir, state_dict, args.safe_serialization)
    scheduler_config = {
        "_class_name": "REPAFlowMatchScheduler",
        "mode": args.mode,
        "path_type": args.path_type,
        "heun": args.heun,
        "num_train_timesteps": 1000,
    }
    scheduler_dir.mkdir(parents=True, exist_ok=True)
    with open(scheduler_dir / "scheduler_config.json", "w", encoding="utf-8") as handle:
        json.dump(scheduler_config, handle, indent=2, sort_keys=True)
        handle.write("\n")
    _write_model_index(output_dir, args.vae)
    print(f"Saved Diffusers-style REPA pipeline to {output_dir}")


if __name__ == "__main__":
    main()
