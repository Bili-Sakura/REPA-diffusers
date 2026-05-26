<h1 align="center"> Representation Alignment for Generation: <br>Training Diffusion Transformers Is Easier Than You Think
</h1>

[![arXiv](https://img.shields.io/badge/arXiv%20paper-2410.06940-b31b1b.svg)](https://arxiv.org/abs/2410.06940)&nbsp;
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/representation-alignment-for-generation/image-generation-on-imagenet-256x256)](https://paperswithcode.com/sota/image-generation-on-imagenet-256x256?p=representation-alignment-for-generation)

<div align="center">
  <a href="https://sihyun.me/" target="_blank">Sihyun&nbsp;Yu</a><sup>1</sup> &ensp; <b>&middot;</b> &ensp;
  <a href="https://www.linkedin.com/in/SangkyungKwak/" target="_blank">Sangkyung&nbsp;Kwak</a><sup>1</sup> &ensp; <b>&middot;</b> &ensp;
  <a href="https://huiwon-jang.github.io/" target="_blank">Huiwon&nbsp;Jang</a><sup>1</sup> &ensp; <b>&middot;</b> &ensp;
  <a href="https://jh-jeong.github.io/" target="_blank">Jongheon&nbsp;Jeong</a><sup>2</sup>
  <br>
  <a href="http://jonathan-huang.org/" target="_blank">Jonathan&nbsp;Huang</a><sup>3</sup> &ensp; <b>&middot;</b> &ensp;
  <a href="https://alinlab.kaist.ac.kr/shin.html" target="_blank">Jinwoo&nbsp;Shin</a><sup>1*</sup>&ensp; <b>&middot;</b> &ensp;
  <a href="https://www.sainingxie.com/" target="_blank">Saining&nbsp;Xie</a><sup>4*</sup><br>
  <sup>1</sup> KAIST &emsp; <sup>2</sup>Korea University &emsp; <sup>3</sup>Scaled Foundations &emsp; <sup>4</sup>New York University &emsp; <br>
  <sup>*</sup>Equal Advising &emsp; <br>
</div>
<h3 align="center">[<a href="https://sihyun.me/REPA">project page</a>]&emsp;[<a href="http://arxiv.org/abs/2410.06940">arXiv</a>]</h3>
<br>

<b>Summary</b>: We propose REPresentation Alignment (REPA), a method that aligns noisy input states in diffusion models with representations from pretrained visual encoders. This significantly improves training efficiency and generation quality. REPA speeds up SiT training by 17.5x and achieves state-of-the-art FID=1.42.

## Diffusers integration

This repository has been refactored into a native [Diffusers](https://github.com/huggingface/diffusers)-style package under `src/diffusers`, following the layout of [NiT-diffusers](https://github.com/Bili-Sakura/NiT-diffusers). The legacy training scripts, standalone samplers, and vendored model code have been removed in favor of:

- `SiTTransformer2DModel` — SiT backbone with REPA projection heads
- `REPAFlowMatchScheduler` — ODE / SDE flow-matching sampling
- `REPAPipeline` — class-conditional generation with a Stable Diffusion VAE

See [README_DIFFUSERS.md](README_DIFFUSERS.md) for convert and sampling instructions.

### Quick start

```bash
pip install -e .

python scripts/convert_repa_to_diffusers.py \
  --checkpoint path/to/checkpoint.pt \
  --output repa-sit-xl-diffusers \
  --model-size sit-xl/2 \
  --legacy \
  --encoder-depth 8 \
  --z-dims 768

python scripts/sample_repa.py \
  --model repa-sit-xl-diffusers \
  --class-label 207 \
  --mode sde \
  --num-inference-steps 250 \
  --guidance-scale 1.8 \
  --guidance-high 0.7
```

## Acknowledgement

This code is built upon [DiT](https://github.com/facebookresearch/DiT), [SiT](https://github.com/willisma/SiT), [edm2](https://github.com/NVlabs/edm2), and [RCG](https://github.com/LTH14/rcg) repositories.

## BibTeX

```bibtex
@inproceedings{yu2025repa,
  title={Representation Alignment for Generation: Training Diffusion Transformers Is Easier Than You Think},
  author={Sihyun Yu and Sangkyung Kwak and Huiwon Jang and Jongheon Jeong and Jonathan Huang and Jinwoo Shin and Saining Xie},
  year={2025},
  booktitle={International Conference on Learning Representations},
}
```
