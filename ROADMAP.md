# tattooGenerator — Roadmap

A Krea-style **real-time** image generator for tattoo artists. The artist draws on a
web canvas and watches it convert, live, into a styled image. Primary style:
**photoreal realism** tattoos (realism is based on real photos, so the generator
produces photoreal output). Other styles come later.

> **North-star priority: responsiveness / snappiness.** Every architectural choice is
> judged first by latency. Secondary goal: **minimum API subscriptions** — it must be
> buildable and runnable locally for free, paying for cloud only by choice (quality) or
> scale (SaaS).

---

## Core decisions

| Topic | Decision | Rationale |
|---|---|---|
| Dev hardware | **RTX 3070, 8 GB** (driver 591.86) | 8 GB rules out real-time Flux → SD1.5 family for the live tier |
| Deployment | **Hybrid** — local-first now, SaaS-ready later | Build snappy locally; keep a clean gateway↔worker seam so hosting is a config swap |
| Speed/quality | **Real-time first** (LCM/Turbo few-step) + a separate slower **final-render** tier | Live feel while drawing; high fidelity on demand |
| Camera rotation | **True 3D rotation** desired → research-grade, **last phase**. ControlNet re-pose is the v1 substitute | Novel-view synthesis is its own sub-project; don't block the product on it |

### Two-tier generation

- **Live tier** — SD1.5 realism checkpoint (Realistic Vision / epiCRealism / DreamShaper) +
  **LCM** (1–4 steps) + **ControlNet** scribble/lineart + **TAESD** fast VAE.
  Target: interactive FPS at 512².
- **Final tier** — SDXL (or Flux later, on a bigger/cloud GPU) + full VAE + upscale, for the
  export the artist actually keeps. One click, one image — fine to take a few seconds.

---

## Architecture (designed for "local now, SaaS later")

```
┌────────────┐   WS (binary)   ┌──────────────┐   in-proc / queue   ┌─────────────────┐
│  Browser   │ ◄─────────────► │  FastAPI WS  │ ◄─────────────────► │  GPU Worker(s)  │
│ Next.js    │  sketch frames  │  Gateway     │   warm pipeline     │ StreamDiffusion │
│ canvas+UI  │  result frames  │ (auth/queue) │                     │  / ComfyUI      │
└────────────┘                 └──────────────┘                     └─────────────────┘
```

The **gateway↔worker** boundary is the whole trick. Local: worker is `localhost`, one GPU,
no queue. SaaS: same gateway + Redis queue + a pool of cloud GPU workers + auth — **no
frontend rewrite**. Build that seam clean from day one.

### Recommended stack

| Layer | Choice | Why |
|---|---|---|
| Frontend | Next.js + React + TypeScript, Tailwind + shadcn/ui (dark theme) | Polished modern dark UI fast |
| Canvas | Plain `<canvas>` + Pointer Events (not Fabric/tldraw for the draw surface) | Lowest input latency; we own the throttle loop |
| Transport | WebSocket, binary WebP/JPEG frames | Lowest-overhead live image stream; avoid base64 |
| Gateway | FastAPI (Python) WS server | Same language as ML worker; clean seam for auth/queue later |
| Live engine | **StreamDiffusion** or warm `diffusers` LCM worker | Purpose-built real-time; model stays resident in VRAM |
| Flexible/final | **ComfyUI** (WS API) | Graph flexibility + quality export path |
| Queue (SaaS) | Redis | Job queue + pub/sub for hosted GPU pool |

> ComfyUI's per-request graph execution adds latency that fights "snappy." Use it for the
> flexible/final tier; prefer a dedicated persistent pipeline for the live loop.

---

## Cloud options (for SaaS / quality, later — not required to build)

| Option | Billing shape | Best for |
|---|---|---|
| **fal.ai real-time** (websocket) | per **GPU-second** (warm runner) | SaaS live tier without owning GPUs |
| **RunPod / Vast.ai** (rented GPU) | per **second**, run your own StreamDiffusion/ComfyUI | 4090-class quality without buying one |
| **Per-image API** (fal/Replicate) | per **image** (~cents) | **Final-render tier only** — per-image billing breaks real-time economically |

---

## Responsiveness playbook

1. **Never reload the model** — one warm pipeline resident in VRAM for the whole session.
2. **1–4 inference steps** (LCM/Turbo). Steps dominate cost.
3. **512² live, upscale on final.** Resolution is quadratic on latency.
4. **Throttle + drop stale frames** — abandon in-flight generation when a newer stroke arrives; always render latest intent.
5. **Binary WebP over WebSocket**, never base64 JSON.
6. **Debounce strokes**, generate on a fixed tick (~80–120 ms), not per pointer event.
7. **fp16 + channels_last + cudnn autotune**; then **TensorRT / StreamDiffusion** for the real gains.
8. **TAESD tiny VAE** for the live decode; full VAE for final render.
9. **`guidance_scale=1.0`** on LCM — anything `>1` enables classifier-free guidance = 2× compute.
10. Optimistic UI: show the raw stroke instantly; let the generated layer trail behind.

---

## Phases

### Phase 0 — Latency spike ✅ DONE (passed)
Prove the 3070 can do real-time before building UI. `phase0/` benchmarks a warm
diffusers LCM + ControlNet-scribble + TAESD pipeline on a static sketch.

**Result @ 512² on RTX 3070 (diffusers baseline, conservative floor):**

| Steps | Median | FPS | VRAM |
|------:|-------:|----:|-----:|
| 1 | 107 ms | **9.3** | ~2.9 GB |
| 2 | 175 ms | 5.7 | ~2.9 GB |
| 4 | 312 ms | 3.2 | ~2.9 GB |

**Conclusion:** real-time is viable on this card; VRAM is a non-issue. Core technical
risk retired. StreamDiffusion + TensorRT expected ~2–3× faster.

### Phase 1 — Real-time engine + live loop (NEXT)
- **Track A — engine:** stand up StreamDiffusion (or tuned warm worker); re-run the
  Phase 0 benchmark to confirm the speedup and pick the live step-count/quality sweet spot.
- **Track B — loop skeleton:** FastAPI WS gateway + minimal `<canvas>` page → throttled
  frames → worker → result back. Ugly UI; goal is *it feels live as you draw*.
- Implement the responsiveness playbook (throttle, drop-stale, binary frames).

### Phase 2 — Dark modern UI
Next.js + Tailwind + shadcn dark theme. Brush controls, "creativity"/denoise slider,
prompt box, side-by-side sketch/result, generation history. Starts feeling like a product.

### Phase 3 — Realism quality + final-render tier
Tune the realism checkpoint, add the slower SDXL "Final Render" button, upscaling, export,
realism-tattoo prompt presets. (Quality work deliberately deferred to here.)

### Phase 4 — Re-pose ("camera angle v1")
ControlNet depth + openpose to regenerate the design on the limb from a new angle — the
pragmatic substitute for true 3D.

### Phase 5 — SaaS architecture
Auth, Redis queue, cloud GPU worker pool (fal.ai realtime or RunPod), per-user sessions,
billing. The gateway seam pays off here — minimal frontend change.

### Phase 6 — R&D: style expansion + true 3D rotation
Other tattoo styles as swappable model/LoRA configs. Image-to-3D / novel-view spike for
literal orbit, kept isolated so it can fail without blocking the product.

---

## Running Phase 0

See [phase0/README.md](phase0/README.md). Quick version (Windows PowerShell, from `phase0/`):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python make_sketch.py
python benchmark.py --sweep
```
