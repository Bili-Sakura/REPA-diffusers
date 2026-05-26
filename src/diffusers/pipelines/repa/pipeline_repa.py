# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Union

import torch
from diffusers.image_processor import VaeImageProcessor
from diffusers.models import AutoencoderKL
from diffusers.pipelines.pipeline_utils import DiffusionPipeline, ImagePipelineOutput
from diffusers.utils.torch_utils import randn_tensor

from ...models.transformers.transformer_sit import SiTTransformer2DModel
from ...schedulers.scheduling_flow_match_repa import REPAFlowMatchScheduler


class REPAPipeline(DiffusionPipeline):
    r"""
    Pipeline for class-conditional image generation with REPA / SiT and a Stable Diffusion VAE.
    """

    model_cpu_offload_seq = "transformer->vae"

    def __init__(
        self,
        transformer: SiTTransformer2DModel,
        scheduler: REPAFlowMatchScheduler,
        vae: AutoencoderKL,
    ):
        super().__init__()
        self.register_modules(transformer=transformer, scheduler=scheduler, vae=vae)
        self.image_processor = VaeImageProcessor(vae_scale_factor=2 ** (len(self.vae.config.block_out_channels) - 1))

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        model_kwargs = dict(kwargs)
        base_path = Path(pretrained_model_name_or_path)
        try:
            return super().from_pretrained(pretrained_model_name_or_path, **kwargs)
        except Exception:
            dtype = model_kwargs.pop("torch_dtype", None)
            transformer = SiTTransformer2DModel.from_pretrained(
                str(base_path / "transformer"), torch_dtype=dtype, **model_kwargs
            )
            scheduler = REPAFlowMatchScheduler.from_pretrained(str(base_path / "scheduler"), **model_kwargs)
            if (base_path / "vae").exists():
                vae = AutoencoderKL.from_pretrained(str(base_path / "vae"), torch_dtype=dtype, **model_kwargs)
            else:
                vae_name_path = base_path / "vae_pretrained_model_name_or_path.txt"
                vae_name = (
                    vae_name_path.read_text(encoding="utf-8").strip()
                    if vae_name_path.exists()
                    else "stabilityai/sd-vae-ft-ema"
                )
                vae = AutoencoderKL.from_pretrained(vae_name, torch_dtype=dtype, **model_kwargs)
            return cls(transformer=transformer, scheduler=scheduler, vae=vae)

    def _get_null_labels(self, batch_size: int, device: torch.device) -> torch.LongTensor:
        return torch.full((batch_size,), self.transformer.config.num_classes, device=device, dtype=torch.long)

    def prepare_latents(
        self,
        batch_size: int,
        num_channels: int,
        height: int,
        width: int,
        dtype: torch.dtype,
        device: torch.device,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    ) -> torch.Tensor:
        vae_scale = 2 ** (len(self.vae.config.block_out_channels) - 1)
        shape = (batch_size, num_channels, height // vae_scale, width // vae_scale)
        return randn_tensor(shape, generator=generator, device=device, dtype=dtype)

    @staticmethod
    def _apply_classifier_free_guidance(
        model_output: torch.Tensor,
        guidance_scale: float,
    ) -> torch.Tensor:
        cond, uncond = model_output.chunk(2)
        return uncond + guidance_scale * (cond - uncond)

    def _predict_velocity(
        self,
        latents: torch.Tensor,
        flow_time: float,
        class_labels: torch.LongTensor,
        null_labels: torch.LongTensor,
        guidance_scale: float,
        guidance_active: bool,
        model_dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        if guidance_active:
            model_input = torch.cat([latents, latents], dim=0)
            labels = torch.cat([class_labels, null_labels], dim=0)
        else:
            model_input = latents
            labels = class_labels

        timestep_batch = torch.full((labels.shape[0],), flow_time, device=device, dtype=model_dtype)
        model_output = self.transformer(
            model_input.to(dtype=model_dtype),
            timestep_batch,
            labels,
            return_dict=True,
        ).sample
        if guidance_active:
            model_output = self._apply_classifier_free_guidance(model_output, guidance_scale)
        return model_output

    def decode_latents(self, latents: torch.Tensor, output_type: str = "pil"):
        scaling_factor = getattr(self.vae.config, "scaling_factor", 0.18215)
        latents = latents / scaling_factor
        if output_type == "latent":
            return latents
        image = self.vae.decode(latents.to(dtype=self.vae.dtype), return_dict=False)[0]
        return self.image_processor.postprocess(image, output_type=output_type)

    @torch.inference_mode()
    def __call__(
        self,
        class_labels: Union[int, List[int], torch.LongTensor],
        height: int = 256,
        width: int = 256,
        num_inference_steps: int = 250,
        guidance_scale: float = 1.0,
        guidance_interval: Tuple[float, float] = (0.0, 1.0),
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        output_type: str = "pil",
        return_dict: bool = True,
    ) -> Union[ImagePipelineOutput, Tuple]:
        device = self._execution_device
        model_dtype = next(self.transformer.parameters()).dtype

        if isinstance(class_labels, int):
            class_labels = [class_labels]
        if not torch.is_tensor(class_labels):
            class_labels = torch.tensor(class_labels, device=device, dtype=torch.long)
        else:
            class_labels = class_labels.to(device=device, dtype=torch.long)
        class_labels = class_labels.reshape(-1)
        batch_size = class_labels.shape[0]

        latents = self.prepare_latents(
            batch_size,
            self.transformer.config.in_channels,
            height,
            width,
            model_dtype,
            device,
            generator,
        ).to(torch.float64)
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        null_labels = self._get_null_labels(batch_size, device)
        guidance_low, guidance_high = guidance_interval
        timesteps = self.scheduler.timesteps

        if self.scheduler.config.mode == "sde":
            step_pairs = list(zip(timesteps[:-2], timesteps[1:-1]))
            final_pair = (timesteps[-2], timesteps[-1])
        else:
            step_pairs = list(zip(timesteps[:-1], timesteps[1:]))
            final_pair = None

        for t_cur, t_next in self.progress_bar(step_pairs):
            flow_time = float(t_cur)
            guidance_active = guidance_scale > 1.0 and guidance_low <= flow_time <= guidance_high
            model_output = self._predict_velocity(
                latents.to(dtype=model_dtype),
                flow_time,
                class_labels,
                null_labels,
                guidance_scale,
                guidance_active,
                model_dtype,
                device,
            )
            latents = self.scheduler.step(
                model_output.to(torch.float64),
                t_cur,
                latents,
                next_timestep=t_next,
                generator=generator,
                final_step=False,
                return_dict=True,
            ).prev_sample

        if final_pair is not None:
            t_cur, t_next = final_pair
            flow_time = float(t_cur)
            guidance_active = guidance_scale > 1.0 and guidance_low <= flow_time <= guidance_high
            model_output = self._predict_velocity(
                latents.to(dtype=model_dtype),
                flow_time,
                class_labels,
                null_labels,
                guidance_scale,
                guidance_active,
                model_dtype,
                device,
            )
            latents = self.scheduler.step(
                model_output.to(torch.float64),
                t_cur,
                latents,
                next_timestep=t_next,
                generator=generator,
                final_step=True,
                return_dict=True,
            ).prev_sample

        image = self.decode_latents(latents.to(dtype=model_dtype), output_type=output_type)
        self.maybe_free_model_hooks()
        if not return_dict:
            return (image,)
        return ImagePipelineOutput(images=image)


REPAPipelineOutput = ImagePipelineOutput
