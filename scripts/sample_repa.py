#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from _bootstrap import load_extensions

load_extensions(REPO_ROOT)

from diffusers.models import AutoencoderKL
from diffusers.models.transformers.transformer_sit import SiTTransformer2DModel
from diffusers.pipelines.repa.pipeline_repa import REPAPipeline
from diffusers.schedulers.scheduling_flow_match_repa import REPAFlowMatchScheduler


def parse_args():
    parser = argparse.ArgumentParser(description="Sample images with a converted Diffusers-style REPA pipeline.")
    parser.add_argument("--model", required=True, help="Path to a converted REPA pipeline directory.")
    parser.add_argument("--class-label", type=int, action="append", required=True, help="ImageNet class id.")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--num-inference-steps", type=int, default=250)
    parser.add_argument("--mode", choices=["ode", "sde"], default="sde")
    parser.add_argument("--guidance-scale", type=float, default=1.8)
    parser.add_argument("--guidance-low", type=float, default=0.0)
    parser.add_argument("--guidance-high", type=float, default=0.7)
    parser.add_argument("--torch-dtype", choices=["float32", "float16", "bfloat16"], default="float16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", default="samples")
    return parser.parse_args()


def load_pipeline(model_dir: Path, dtype: torch.dtype, device: str) -> REPAPipeline:
    scheduler_config = json.loads((model_dir / "scheduler" / "scheduler_config.json").read_text(encoding="utf-8"))
    scheduler = REPAFlowMatchScheduler.from_config(scheduler_config)

    transformer = SiTTransformer2DModel.from_pretrained(str(model_dir / "transformer"), torch_dtype=dtype)
    vae_path_file = model_dir / "vae_pretrained_model_name_or_path.txt"
    if (model_dir / "vae").exists():
        vae = AutoencoderKL.from_pretrained(str(model_dir / "vae"), torch_dtype=dtype)
    elif vae_path_file.exists():
        vae_name = vae_path_file.read_text(encoding="utf-8").strip()
        vae = AutoencoderKL.from_pretrained(vae_name, torch_dtype=dtype)
    else:
        vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema", torch_dtype=dtype)

    return REPAPipeline(transformer=transformer, scheduler=scheduler, vae=vae).to(device)


def main():
    args = parse_args()
    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.torch_dtype]
    generator_device = args.device if args.device != "cpu" and torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device=generator_device)
    if args.seed is not None:
        generator.manual_seed(args.seed)

    pipe = load_pipeline(Path(args.model), dtype=dtype, device=args.device)
    if args.mode != pipe.scheduler.config.mode:
        pipe.scheduler = REPAFlowMatchScheduler.from_config({**dict(pipe.scheduler.config), "mode": args.mode})

    output = pipe(
        class_labels=args.class_label,
        height=args.height,
        width=args.width,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        guidance_interval=(args.guidance_low, args.guidance_high),
        generator=generator,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(output.images):
        image.save(output_dir / f"{index:06d}.png")


if __name__ == "__main__":
    main()
