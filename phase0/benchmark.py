"""
Phase 0 latency benchmark for the real-time tattoo generator.

Goal: measure REAL steady-state per-frame latency / FPS on this machine for the
"live tier" pipeline:  SD1.5 realism checkpoint + LCM (few-step) + ControlNet scribble.

It keeps the model warm in VRAM (exactly like the production live loop will) and
feeds the SAME static sketch through it N times, timing only the steady state.

Usage (after installing deps -- see README.md):
    python make_sketch.py
    python benchmark.py
    python benchmark.py --steps 4 --size 512 --iters 50
    python benchmark.py --checkpoint SG161222/Realistic_Vision_V5.1_noVAE --vae stabilityai/sd-vae-ft-mse

Outputs timing stats to the console and saves the last generated frame to out.png
so you can eyeball quality vs. speed.
"""
import argparse
import statistics
import time

import torch
from PIL import Image


def log(msg: str) -> None:
    print(f"[phase0] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="Lykon/dreamshaper-8",
                    help="SD1.5 diffusers checkpoint. Try SG161222/Realistic_Vision_V5.1_noVAE "
                         "(then also pass --vae stabilityai/sd-vae-ft-mse).")
    ap.add_argument("--vae", default=None, help="Optional separate VAE repo (for *_noVAE checkpoints).")
    ap.add_argument("--controlnet", default="lllyasviel/control_v11p_sd15_scribble")
    ap.add_argument("--lcm-lora", default="latent-consistency/lcm-lora-sdv1-5")
    ap.add_argument("--sketch", default="sketch.png")
    ap.add_argument("--prompt", default="photorealistic rose tattoo on skin, fine detail, "
                                        "black and grey realism, sharp shading, high detail")
    ap.add_argument("--negative", default="blurry, lowres, deformed, text, watermark, cartoon")
    ap.add_argument("--steps", type=int, default=4, help="LCM steps (try 1, 2, 4).")
    ap.add_argument("--sweep", action="store_true",
                    help="Benchmark steps 1,2,4 in one warm run (overrides --steps).")
    ap.add_argument("--guidance", type=float, default=1.0,
                    help="Keep at 1.0 for LCM. >1 enables classifier-free guidance = 2x compute.")
    ap.add_argument("--cn-scale", type=float, default=0.8, help="ControlNet conditioning scale.")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--iters", type=int, default=30, help="Timed iterations.")
    ap.add_argument("--warmup", type=int, default=5, help="Untimed warmup iterations.")
    ap.add_argument("--taesd", dest="taesd", action="store_true", default=True,
                    help="Use TAESD tiny VAE for fast decode (default on; the live tier).")
    ap.add_argument("--full-vae", dest="taesd", action="store_false",
                    help="Use the full VAE (slower decode, higher fidelity).")
    ap.add_argument("--out", default="out.png")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA not available. You almost certainly installed CPU torch.\n"
            "Reinstall with the CUDA wheel -- see README.md."
        )

    device = "cuda"
    dtype = torch.float16
    torch.backends.cudnn.benchmark = True  # autotune conv kernels for fixed input size
    gpu_name = torch.cuda.get_device_name(0)
    log(f"GPU: {gpu_name}")
    log(f"checkpoint={args.checkpoint}  controlnet={args.controlnet}")
    log(f"steps={args.steps}  size={args.size}  guidance={args.guidance}  cn_scale={args.cn_scale}")

    from diffusers import (
        StableDiffusionControlNetPipeline,
        ControlNetModel,
        LCMScheduler,
        AutoencoderKL,
        AutoencoderTiny,
    )

    log("loading ControlNet...")
    controlnet = ControlNetModel.from_pretrained(args.controlnet, torch_dtype=dtype)

    pipe_kwargs = dict(controlnet=controlnet, torch_dtype=dtype, safety_checker=None,
                       requires_safety_checker=False)
    if args.taesd:
        log("loading TAESD tiny VAE (fast decode)...")
        pipe_kwargs["vae"] = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=dtype)
    elif args.vae:
        log(f"loading VAE {args.vae}...")
        pipe_kwargs["vae"] = AutoencoderKL.from_pretrained(args.vae, torch_dtype=dtype)

    log("loading checkpoint pipeline (first run downloads several GB)...")
    pipe = StableDiffusionControlNetPipeline.from_pretrained(args.checkpoint, **pipe_kwargs)

    log("applying LCM LoRA + LCM scheduler...")
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    pipe.load_lora_weights(args.lcm_lora)
    pipe.fuse_lora()

    pipe = pipe.to(device)
    pipe.unet.to(memory_format=torch.channels_last)
    pipe.controlnet.to(memory_format=torch.channels_last)
    pipe.set_progress_bar_config(disable=True)

    # Load + size the control sketch.
    try:
        control = Image.open(args.sketch).convert("RGB").resize((args.size, args.size))
    except FileNotFoundError:
        raise SystemExit(f"Sketch '{args.sketch}' not found. Run: python make_sketch.py")

    generator = torch.Generator(device=device).manual_seed(0)

    def one_frame(steps: int) -> Image.Image:
        return pipe(
            prompt=args.prompt,
            negative_prompt=args.negative if args.guidance > 1.0 else None,
            image=control,
            num_inference_steps=steps,
            guidance_scale=args.guidance,
            controlnet_conditioning_scale=args.cn_scale,
            width=args.size,
            height=args.size,
            generator=generator,
        ).images[0]

    def measure(steps: int):
        with torch.inference_mode():
            for _ in range(args.warmup):
                one_frame(steps)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            times, last = [], None
            for _ in range(args.iters):
                t0 = time.perf_counter()
                last = one_frame(steps)
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1000.0)
        last.save(args.out)
        times.sort()
        return {
            "steps": steps,
            "mean": statistics.mean(times),
            "median": statistics.median(times),
            "p95": times[int(len(times) * 0.95) - 1],
            "min": times[0], "max": times[-1],
            "vram": torch.cuda.max_memory_allocated() / (1024 ** 2),
        }

    step_list = [1, 2, 4] if args.sweep else [args.steps]
    results = []
    for s in step_list:
        log(f"warmup+timing for {s} step(s)...")
        results.append(measure(s))

    vae_tag = "TAESD" if args.taesd else "full-VAE"
    print("\n" + "=" * 60)
    print(f"  RESULTS  ({gpu_name}, {args.size}x{args.size}, {vae_tag}, guidance={args.guidance})")
    print("=" * 60)
    print(f"  {'steps':>5} | {'median ms':>9} | {'FPS':>5} | {'p95 ms':>7} | {'VRAM MiB':>8}")
    print("  " + "-" * 52)
    for r in results:
        print(f"  {r['steps']:>5} | {r['median']:>9.1f} | {1000/r['median']:>5.1f} | "
              f"{r['p95']:>7.1f} | {r['vram']:>8.0f}")
    print("=" * 60)
    print(f"  saved last sample -> {args.out}")
    print("  Rule of thumb: >10 FPS feels live, >15 FPS feels snappy.")


if __name__ == "__main__":
    main()
