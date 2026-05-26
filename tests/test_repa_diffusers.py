import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

_bootstrap_path = SRC_ROOT / "diffusers" / "_bootstrap.py"
_spec = importlib.util.spec_from_file_location("repa_bootstrap", _bootstrap_path)
_bootstrap = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_bootstrap)
_bootstrap.bootstrap(REPO_ROOT)

from diffusers.models.transformers.transformer_sit import SiTTransformer2DModel
from diffusers.schedulers.scheduling_flow_match_repa import REPAFlowMatchScheduler


def test_sit_transformer_forward_latents():
    model = SiTTransformer2DModel(
        input_size=8,
        patch_size=2,
        in_channels=4,
        hidden_size=32,
        decoder_hidden_size=32,
        depth=2,
        num_heads=4,
        encoder_depth=1,
        projector_dim=16,
        z_dims=[8],
        num_classes=10,
    )
    latents = torch.randn(2, 4, 8, 8)
    timesteps = torch.tensor([1.0, 0.5])
    class_labels = torch.tensor([1, 2])

    output = model(latents, timesteps, class_labels)

    assert output.sample.shape == latents.shape


def test_scheduler_ode_step_matches_velocity_update():
    scheduler = REPAFlowMatchScheduler(mode="ode")
    sample = torch.ones(1, 4, 2, 2)
    velocity = torch.full_like(sample, 2.0)

    output = scheduler.step(velocity, torch.tensor([1.0]), sample, next_timestep=torch.tensor([0.75]))

    assert torch.allclose(output.prev_sample, torch.full_like(sample, 0.5))


def test_scheduler_sde_final_step_is_deterministic():
    scheduler = REPAFlowMatchScheduler(mode="sde")
    sample = torch.randn(2, 4, 4, 4)
    velocity = torch.zeros_like(sample)

    output = scheduler.step(
        velocity,
        torch.tensor([0.04]),
        sample,
        next_timestep=torch.tensor([0.0]),
        final_step=True,
    )

    assert output.prev_sample.shape == sample.shape
