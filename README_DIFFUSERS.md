REPA Diffusers integration
==========================

This repository provides a native [Diffusers](https://github.com/huggingface/diffusers)-style layout for REPA (Representation Alignment for Generation) and SiT. The implementation lives under `src/diffusers`:

- `models/transformers/transformer_sit.py` — `SiTTransformer2DModel` (`ModelMixin` / `ConfigMixin`)
- `schedulers/scheduling_flow_match_repa.py` — `REPAFlowMatchScheduler` with ODE and SDE sampling
- `pipelines/repa/pipeline_repa.py` — `REPAPipeline` for class-conditional generation with a Stable Diffusion VAE
- `scripts/convert_repa_to_diffusers.py` — converts original REPA / SiT checkpoints into a Diffusers pipeline directory

Convert a checkpoint
--------------------

```bash
python scripts/convert_repa_to_diffusers.py \
  --checkpoint path/to/checkpoint.pt \
  --output repa-sit-xl-diffusers \
  --model-size sit-xl/2 \
  --legacy \
  --encoder-depth 8 \
  --z-dims 768 \
  --mode sde
```

The output directory contains:

```text
model_index.json
scheduler/scheduler_config.json
transformer/config.json
transformer/diffusion_pytorch_model.safetensors
vae_pretrained_model_name_or_path.txt
```

Sample from a converted checkpoint
----------------------------------

```bash
python scripts/sample_repa.py \
  --model repa-sit-xl-diffusers \
  --class-label 207 \
  --height 256 \
  --width 256 \
  --mode sde \
  --num-inference-steps 250 \
  --guidance-scale 1.8 \
  --guidance-low 0.0 \
  --guidance-high 0.7
```

Install locally
---------------

```bash
pip install -e .
```

For upstreaming to `huggingface/diffusers`, copy the files under `src/diffusers` into the corresponding Diffusers package locations and register the classes in Diffusers' lazy import tables.
