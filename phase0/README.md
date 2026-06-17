# Phase 0 — Latency Spike

**Goal:** measure the *real* per-frame latency / FPS of the live-tier pipeline
(SD1.5 realism checkpoint + LCM few-step + ControlNet scribble) on your actual
RTX 3070, before building any UI. This number decides the whole project.

## What it does

Keeps one diffusion model warm in VRAM (like the production live loop will) and
runs the **same static sketch** through it many times, timing only steady state.
Reports mean / median / p95 latency, FPS, and peak VRAM, and saves a sample image
so you can judge quality vs. speed.

## Setup (Windows PowerShell)

Run these from the `phase0` folder.

```powershell
# 1. Create + activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# If activation is blocked, run once:  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# 2. Install CUDA-enabled PyTorch FIRST (this is the critical step).
#    cu124 wheels work with your driver 591.86.
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 3. Install the rest
pip install -r requirements.txt

# 4. Sanity check that torch sees the GPU (should print: True  NVIDIA GeForce RTX 3070)
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Run

```powershell
python make_sketch.py          # creates sketch.png (white-on-black test scribble)
python benchmark.py            # default: 4 LCM steps, 512x512
```

First run downloads several GB of model weights (cached afterward in your HF cache).

### Explore the speed / quality tradeoff

```powershell
python benchmark.py --steps 1     # fastest, roughest
python benchmark.py --steps 2
python benchmark.py --steps 4     # best quality of the few-step range
```

### Try the dedicated realism checkpoint

`dreamshaper-8` (the default) is a solid self-contained all-rounder. For maximum
photoreal skin, try Realistic Vision (needs a separate VAE):

```powershell
python benchmark.py --checkpoint SG161222/Realistic_Vision_V5.1_noVAE --vae stabilityai/sd-vae-ft-mse
```

## Reading the result

- **> 15 FPS** → snappy; the Krea-style live feel is very achievable here.
- **10–15 FPS** → live enough; good target for Phase 1.
- **< 8 FPS** → we lean harder on optimizations (TensorRT / StreamDiffusion engine,
  smaller VAE / TAESD, lower res) before committing to the local live loop.

These `diffusers` numbers are the **conservative floor** — Phase 1's StreamDiffusion
engine (stream batching + TensorRT) is meaningfully faster than this baseline.

## Troubleshooting

- `CUDA not available` → you installed CPU torch. Redo step 2 with the `cu124` index URL.
- Out-of-memory at 512² → close other GPU apps (browser, games); 8 GB is tight but enough.
- LoRA load error → ensure `peft` installed (`pip install -r requirements.txt`).
