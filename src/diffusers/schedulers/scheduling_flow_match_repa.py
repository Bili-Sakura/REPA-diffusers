# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import numpy as np
import torch

try:
    from diffusers.configuration_utils import ConfigMixin, register_to_config
    from diffusers.schedulers.scheduling_utils import SchedulerMixin
    from diffusers.utils import BaseOutput
except Exception:  # pragma: no cover
    class BaseOutput(dict):
        def __post_init__(self):
            self.update(self.__dict__)

    class _Config(dict):
        def __getattr__(self, key):
            try:
                return self[key]
            except KeyError as error:
                raise AttributeError(key) from error

    class ConfigMixin:
        config_name = "scheduler_config.json"

    class SchedulerMixin:
        pass

    def register_to_config(init):
        def wrapper(self, *args, **kwargs):
            import inspect

            signature = inspect.signature(init)
            bound = signature.bind(self, *args, **kwargs)
            bound.apply_defaults()
            self.config = _Config({key: value for key, value in bound.arguments.items() if key != "self"})
            init(self, *args, **kwargs)

        return wrapper


@dataclass
class REPAFlowMatchSchedulerOutput(BaseOutput):
    prev_sample: torch.FloatTensor


def _expand_t_like_x(timestep: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
    dims = [1] * (len(sample.size()) - 1)
    return timestep.view(timestep.size(0), *dims)


def _get_score_from_velocity(velocity: torch.Tensor, sample: torch.Tensor, timestep: torch.Tensor, path_type: str):
    timestep = _expand_t_like_x(timestep, sample)
    if path_type == "linear":
        alpha_t, d_alpha_t = 1 - timestep, torch.ones_like(sample, device=sample.device) * -1
        sigma_t, d_sigma_t = timestep, torch.ones_like(sample, device=sample.device)
    elif path_type == "cosine":
        alpha_t = torch.cos(timestep * np.pi / 2)
        sigma_t = torch.sin(timestep * np.pi / 2)
        d_alpha_t = -np.pi / 2 * torch.sin(timestep * np.pi / 2)
        d_sigma_t = np.pi / 2 * torch.cos(timestep * np.pi / 2)
    else:
        raise NotImplementedError(f"Unknown path_type: {path_type}")

    mean = sample
    reverse_alpha_ratio = alpha_t / d_alpha_t
    var = sigma_t**2 - reverse_alpha_ratio * d_sigma_t * sigma_t
    return (reverse_alpha_ratio * velocity - mean) / var


class REPAFlowMatchScheduler(SchedulerMixin, ConfigMixin):
    """
    Flow-matching scheduler for REPA / SiT with ODE (Euler) and SDE (Euler-Maruyama) sampling.
    """

    config_name = "scheduler_config.json"
    order = 1

    @register_to_config
    def __init__(
        self,
        num_train_timesteps: int = 1000,
        mode: str = "ode",
        path_type: str = "linear",
        heun: bool = False,
        sde_t_min: float = 0.04,
    ):
        self.num_train_timesteps = num_train_timesteps
        self.timesteps = None

    def set_timesteps(self, num_inference_steps: int, device: Union[str, torch.device] = None):
        if self.config.mode == "sde":
            timesteps = torch.linspace(1.0, self.config.sde_t_min, num_inference_steps, dtype=torch.float64)
            timesteps = torch.cat([timesteps, torch.tensor([0.0], dtype=torch.float64)])
        else:
            timesteps = torch.linspace(1.0, 0.0, num_inference_steps + 1, dtype=torch.float64)
        self.timesteps = timesteps.to(device=device)

    def step(
        self,
        model_output: torch.Tensor,
        timestep: Union[float, torch.Tensor],
        sample: torch.Tensor,
        next_timestep: Optional[Union[float, torch.Tensor]] = None,
        generator: Optional[torch.Generator] = None,
        final_step: bool = False,
        return_dict: bool = True,
    ) -> Union[REPAFlowMatchSchedulerOutput, Tuple[torch.Tensor]]:
        if self.config.mode == "ode":
            prev_sample = self._ode_step(model_output, timestep, sample, next_timestep)
        else:
            prev_sample = self._sde_step(
                model_output, timestep, sample, next_timestep, generator=generator, final_step=final_step
            )

        if not return_dict:
            return (prev_sample,)
        return REPAFlowMatchSchedulerOutput(prev_sample=prev_sample)

    def _ode_step(
        self,
        model_output: torch.Tensor,
        timestep: Union[float, torch.Tensor],
        sample: torch.Tensor,
        next_timestep: Optional[Union[float, torch.Tensor]] = None,
    ) -> torch.Tensor:
        t_cur = float(timestep) if not torch.is_tensor(timestep) else float(timestep.item())
        if next_timestep is None:
            raise ValueError("next_timestep is required for ODE stepping.")
        t_next = float(next_timestep) if not torch.is_tensor(next_timestep) else float(next_timestep.item())
        return sample + (t_next - t_cur) * model_output

    def _sde_step(
        self,
        model_output: torch.Tensor,
        timestep: Union[float, torch.Tensor],
        sample: torch.Tensor,
        next_timestep: Optional[Union[float, torch.Tensor]] = None,
        generator: Optional[torch.Generator] = None,
        final_step: bool = False,
    ) -> torch.Tensor:
        t_cur = float(timestep) if not torch.is_tensor(timestep) else float(timestep.item())
        t_next = float(next_timestep) if not torch.is_tensor(next_timestep) else float(next_timestep.item())
        dt = t_next - t_cur

        if torch.is_tensor(timestep):
            time_input = timestep.to(device=sample.device, dtype=sample.dtype)
            if time_input.ndim == 0:
                time_input = time_input.reshape(1).expand(sample.shape[0])
        else:
            time_input = torch.full((sample.shape[0],), t_cur, device=sample.device, dtype=sample.dtype)

        diffusion = 2 * t_cur
        score = _get_score_from_velocity(model_output, sample, time_input, self.config.path_type)
        drift = model_output - 0.5 * diffusion * score

        if final_step:
            return sample + dt * drift

        noise = torch.randn(sample.shape, generator=generator, device=sample.device, dtype=sample.dtype)
        return sample + drift * dt + torch.sqrt(torch.tensor(diffusion, device=sample.device, dtype=sample.dtype)) * noise * torch.sqrt(
            torch.abs(torch.tensor(dt, device=sample.device, dtype=sample.dtype))
        )
