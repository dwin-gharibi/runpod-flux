# Runpod Flux.1 Serverless

Production-grade serverless GPU worker for **Flux.1**, Black Forest Labs' open-weights
text-to-image model that consistently beats SDXL on prompt adherence, typography, and
photorealism. Supports text-to-image, image-to-image, inpainting, ControlNet (Canny &
Depth), batched prompts, multi-image output per prompt, LoRA loading, and deterministic
seeded generation — all wrapped in a single `handler.py`.

Backed by [`diffusers`](https://github.com/huggingface/diffusers) Flux pipelines:
`FluxPipeline`, `FluxImg2ImgPipeline`, `FluxInpaintPipeline`, and
`FluxControlNetPipeline`. One pipeline is cached per
`(model, task, dtype)` combination so repeated calls reuse loaded weights.

---

## Why Flux

| Aspect                | Flux                                                                                       | SDXL                       |
|-----------------------|--------------------------------------------------------------------------------------------|----------------------------|
| Quality (Elo, Artificial Analysis Q2 2025) | Higher                                                       | Lower                      |
| Prompt adherence      | Significantly stronger — better at counting, spatial relations, long descriptions          | Weaker                     |
| Typography            | Can actually render readable text                                                          | Mostly fails               |
| Architecture          | 12B parameter rectified-flow transformer (DiT)                                             | UNet                       |
| Text encoders         | T5-XXL + CLIP-L (much more context)                                                        | CLIP-L + OpenCLIP-G        |
| Schnell variant       | 4-step distilled, Apache-2.0 (commercial OK)                                               | SDXL-Turbo is also fast    |
| Dev variant           | Highest quality; FLUX.1 Non-Commercial Research License (gated)                            | SDXL base is commercial-OK |

Flux.1 was the first open model to beat Midjourney v6 and Ideogram on the
LMSYS Chatbot Arena image leaderboard at launch. Schnell is fast enough to be
the default for product workloads; Dev is reserved for high-quality offline jobs.

---

## Model variants

| Model id                                     | Steps | Guidance | License                          | Best for                              |
|----------------------------------------------|-------|----------|----------------------------------|---------------------------------------|
| `black-forest-labs/FLUX.1-schnell` (default) | 4     | 0.0      | Apache-2.0                       | Fast generation, commercial use       |
| `black-forest-labs/FLUX.1-dev`               | 50    | 3.5      | FLUX.1 Non-Commercial Research   | Best quality, research, gated         |
| `black-forest-labs/FLUX.1-Canny-dev`         | 50    | 3.5      | FLUX.1 Non-Commercial Research   | Canny-edge conditioned generation     |
| `black-forest-labs/FLUX.1-Depth-dev`         | 50    | 3.5      | FLUX.1 Non-Commercial Research   | Depth-map conditioned generation      |
| `black-forest-labs/FLUX.1-Redux-dev`         | 50    | 3.5      | FLUX.1 Non-Commercial Research   | Image variation / re-imagining        |

> The dev variants are **gated** on Hugging Face. You must (1) accept the license at
> [huggingface.co/black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev)
> and (2) set the `HF_TOKEN` environment variable on this worker. The container
> will fail at first model load if the token is missing or the license has not been
> accepted by that token's owner.

`FluxControlNetPipeline` is a separate code path. It composes a regular Flux base
model with a `FluxControlNetModel` loaded from
[InstantX/FLUX.1-dev-Controlnet-Canny](https://huggingface.co/InstantX/FLUX.1-dev-Controlnet-Canny)
or
[InstantX/FLUX.1-dev-Controlnet-Depth](https://huggingface.co/InstantX/FLUX.1-dev-Controlnet-Depth).
You can use either Schnell or Dev as the base.

To allow any HuggingFace repo id (e.g. your own fine-tune, community forks),
set `FLUX_ALLOW_ANY=true` on the worker. The curated allowlist above is the
default for safety.

---

## Input schema

All requests go through the standard Runpod envelope:

```json
{ "input": { ... } }
```

### Common fields

| Field                          | Type             | Default                              | Notes                                                            |
|--------------------------------|------------------|--------------------------------------|------------------------------------------------------------------|
| `task`                         | string           | `"text_to_image"`                    | `"text_to_image"`, `"image_to_image"`, `"inpainting"`, `"controlnet"` |
| `prompt`                       | string           | —                                    | Used when `prompts` is absent                                    |
| `prompts`                      | string[]         | —                                    | Batched prompts; overrides `prompt`                              |
| `model`                        | string           | env `FLUX_MODEL`                     | HF repo id from the allowlist                                    |
| `seed`                         | int \| null      | random                               | `null` or `"random"` picks a fresh seed and reports it back      |
| `num_inference_steps`          | int              | 4 (schnell) / 50 (dev)               | Per-model defaults                                               |
| `guidance_scale`               | float            | 0.0 (schnell) / 3.5 (dev)            | Flux uses **classifier-free guidance through guidance distillation**; schnell wants 0.0 |
| `max_sequence_length`          | int              | 256 (schnell) / 512 (dev)            | T5 context length for the prompt                                 |
| `width`                        | int              | 1024                                 | Multiple of 8 recommended                                        |
| `height`                       | int              | 1024                                 | Multiple of 8 recommended                                        |
| `num_images_per_prompt`        | int              | 1                                    | How many samples per prompt                                      |
| `dtype`                        | string           | `bf16` on CUDA                       | `bf16` / `fp16` / `fp32`                                         |
| `output_format`                | string           | `"png"`                              | `"png"`, `"jpg"`, `"webp"`                                       |
| `jpeg_quality`                 | int              | 95                                   | Quality used for jpg + webp                                      |
| `lora_url`                     | string           | —                                    | HF repo id (e.g. `alvdansen/frosting_lane_flux`) or `.safetensors` URL |
| `lora_scale`                   | float            | 1.0                                  | Fuse scale for the LoRA                                          |

### Task-specific fields

**`image_to_image`**

| Field             | Type         | Notes                                                         |
|-------------------|--------------|---------------------------------------------------------------|
| `init_image_url`  | string       | URL of the source image                                       |
| `init_image_b64`  | string       | Raw base64 or `data:image/...;base64,...`                     |
| `strength`        | float (0..1) | How much to denoise (0=keep input, 1=full regenerate)         |

**`inpainting`**

| Field             | Type      | Notes                                                            |
|-------------------|-----------|------------------------------------------------------------------|
| `init_image_url`  | string    | Source image                                                     |
| `init_image_b64`  | string    | Or base64                                                        |
| `mask_image_url`  | string    | White = repaint, black = keep                                    |
| `mask_image_b64`  | string    | Or base64                                                        |
| `strength`        | float     | Strength inside the masked region                                |

**`controlnet`**

| Field                              | Type         | Notes                                                  |
|------------------------------------|--------------|--------------------------------------------------------|
| `control_type`                     | string       | `"canny"` or `"depth"`                                 |
| `control_image_url`                | string       | The pre-rendered canny or depth map                    |
| `control_image_b64`                | string       | Or base64                                              |
| `controlnet_conditioning_scale`    | float        | 0.6 is a good starting point                           |

> Flux ControlNet expects the user to provide an already-preprocessed control map.
> If you need to generate canny/depth from a raw image, run that step client-side
> (e.g. `cv2.Canny`) or pair this worker with the `runpod-controlnet` sibling.

---

## Output schema

```json
{
  "results": [
    {
      "prompt": "a cat painted in the style of monet",
      "seed_used": 1234,
      "images_b64": ["iVBORw0KGgoAAAA..."],
      "steps": 4,
      "guidance_scale": 0.0,
      "model": "black-forest-labs/FLUX.1-schnell"
    }
  ],
  "model": "black-forest-labs/FLUX.1-schnell",
  "task": "text_to_image",
  "count": 1,
  "lora_url": null,
  "lora_scale": null,
  "dtype": "bfloat16",
  "control_type": null,
  "defaults": {
    "output_format": "png",
    "jpeg_quality": 95,
    "num_images_per_prompt": 1,
    "num_inference_steps": 4,
    "guidance_scale": 0.0,
    "max_sequence_length": 256,
    "width": 1024,
    "height": 1024
  }
}
```

Each prompt's result carries its own `error` field if the underlying pipeline
call raised (e.g. CUDA OOM mid-batch). The rest of the batch still completes.

---

## Example payloads

### 1. Schnell fast text-to-image

```json
{
  "input": {
    "prompt": "a serene Japanese garden in autumn, koi pond, soft warm light",
    "width": 1024,
    "height": 1024,
    "seed": 42
  }
}
```

### 2. Dev high-quality text-to-image

```json
{
  "input": {
    "prompt": "an art-nouveau poster of a peregrine falcon, gilded ornaments, by Alphonse Mucha",
    "model": "black-forest-labs/FLUX.1-dev",
    "num_inference_steps": 50,
    "guidance_scale": 3.5,
    "max_sequence_length": 512,
    "width": 1024,
    "height": 1536,
    "seed": 7
  }
}
```

### 3. Batched prompts

```json
{
  "input": {
    "prompts": [
      "a friendly robot sipping coffee at a Parisian cafe",
      "an octopus playing a grand piano in a flooded ballroom",
      "a tiny astronaut riding a glowing jellyfish through neon clouds"
    ],
    "model": "black-forest-labs/FLUX.1-schnell",
    "width": 1024,
    "height": 1024,
    "seed": 11
  }
}
```

### 4. Multiple images per prompt

```json
{
  "input": {
    "prompt": "a watercolor of a 19th century harbor at golden hour",
    "num_images_per_prompt": 4,
    "width": 1024,
    "height": 1024,
    "seed": 314
  }
}
```

### 5. Image-to-image (style transfer)

```json
{
  "input": {
    "task": "image_to_image",
    "prompt": "the same scene re-rendered as a vivid oil painting, palette-knife strokes",
    "init_image_url": "https://example.com/photo.jpg",
    "strength": 0.6,
    "seed": 17
  }
}
```

### 6. Inpainting

```json
{
  "input": {
    "task": "inpainting",
    "prompt": "a vibrant tropical flower in full bloom",
    "init_image_url": "https://example.com/source.jpg",
    "mask_image_url": "https://example.com/mask.png",
    "width": 1024,
    "height": 1024,
    "seed": 4
  }
}
```

### 7. Canny ControlNet

```json
{
  "input": {
    "task": "controlnet",
    "control_type": "canny",
    "prompt": "a futuristic skyscraper, clean architectural rendering, dusk lighting",
    "model": "black-forest-labs/FLUX.1-dev",
    "control_image_url": "https://example.com/canny_edges.png",
    "controlnet_conditioning_scale": 0.6,
    "width": 1024,
    "height": 1024,
    "num_inference_steps": 28,
    "guidance_scale": 3.5,
    "seed": 5
  }
}
```

### 8. Depth ControlNet

```json
{
  "input": {
    "task": "controlnet",
    "control_type": "depth",
    "prompt": "a moss-covered ruined temple, soft volumetric light through trees",
    "model": "black-forest-labs/FLUX.1-dev",
    "control_image_url": "https://example.com/depth_map.png",
    "controlnet_conditioning_scale": 0.7,
    "width": 1024,
    "height": 1024,
    "num_inference_steps": 28,
    "guidance_scale": 3.5,
    "seed": 23
  }
}
```

### 9. LoRA on Schnell

```json
{
  "input": {
    "prompt": "a pixel art knight battling a dragon, retro 16-bit aesthetic",
    "model": "black-forest-labs/FLUX.1-schnell",
    "lora_url": "alvdansen/frosting_lane_flux",
    "lora_scale": 0.85,
    "width": 1024,
    "height": 1024,
    "seed": 1234
  }
}
```

### 10. WebP output, custom dtype

```json
{
  "input": {
    "prompt": "a misty mountain pass at dawn, hyperreal landscape photo",
    "width": 1024,
    "height": 1024,
    "dtype": "bf16",
    "output_format": "webp",
    "jpeg_quality": 90,
    "seed": 88
  }
}
```

---

## VRAM and performance notes

Flux is a **12B parameter** rectified-flow transformer. Memory is the dominant
cost; throughput is acceptable on any modern data-center GPU.

| Configuration                                | VRAM (full bf16) | Notes                                                       |
|----------------------------------------------|------------------|-------------------------------------------------------------|
| Schnell, 1024², 1 image                      | ~22-24 GB        | Fits on RTX 4090 / L4 / L40S / A10G / A100                  |
| Dev, 1024², 1 image                          | ~24 GB           | Same memory, just more steps                                |
| ControlNet on top                            | +2-3 GB          | Extra adapter network                                       |
| `FLUX_ENABLE_OFFLOAD=true`                   | ~12 GB           | Diffusers CPU offload, 2-3x slower; runs on 12-16 GB cards  |
| `num_images_per_prompt > 1`                  | linear in `n`    | Batches share denoising compute but not VAE memory          |

**Throughput on an RTX 4090 (Schnell, 4 steps, 1024², bf16):** roughly 1.5 s per image
warm (after pipeline load). The first request triggers a one-time cold start of
30-90 s while diffusers downloads the model into `HF_HOME`.

**Tips**

- For lowest latency: pre-warm with a 64×64 dummy request when the worker boots.
- For lowest cost: use Schnell with `num_images_per_prompt: 4` to amortize denoise.
- If VRAM-limited: set `FLUX_ENABLE_OFFLOAD=true`. You'll trade ~30% latency for ~50% memory.
- ControlNet at lower scales (0.4-0.6) gives the model more freedom; high scales (0.8-1.0)
  force tight adherence to the control map.

---

## Sampling tips

- **Schnell wants `guidance_scale=0.0`.** It's a guidance-distilled model and high CFG
  destroys output quality. Just leave the default.
- **Dev wants `guidance_scale=3.5`** as a good starting point; experiment in 2.5-5.0.
- **Step counts.** Schnell barely improves past 4 steps. Dev shows diminishing returns
  past 50. Stick to defaults unless you have a specific quality target.
- **`max_sequence_length`.** Bump to 512 for very long prompts on dev. The T5 encoder
  benefits from the extra context; Schnell tops out earlier.
- **Resolution.** Flux is trained at multiples of 64 in roughly the 0.5-2.0 megapixel range.
  Common picks: 1024×1024, 1024×1536 (portrait), 1536×1024 (landscape), 768×1344 (mobile).
- **Negative prompts.** Flux currently does **not** support negative prompts in `diffusers`
  the way SD/SDXL do. Don't bother passing one.
- **Seed reuse.** The same `(prompt, seed, width, height, steps, guidance)` tuple is
  deterministic on a given pipeline + dtype + GPU. Use it for A/B comparisons.

---

## Deployment

### Local Docker build

```bash
cd runpod-flux
docker build -t runpod-flux .
```

### Runpod Hub

This project includes a `.runpod/hub.json` and `.runpod/tests.json`. To publish:

1. Push to a GitHub repo at the path `runpod-flux/`.
2. Connect the repo to the Runpod Hub from the Runpod dashboard.
3. The hub picks up the `.runpod/` directory automatically, including the curated
   presets (Schnell / Dev / Canny / Depth / Img2Img).
4. Configure the required env vars on the resulting endpoint:
   - `FLUX_MODEL` — default base model id.
   - `HF_HOME` — model cache dir. Use a network volume for warm starts.
   - `HF_TOKEN` — **required** for dev variants. Generate at
     [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
   - `FLUX_ALLOW_ANY` — set to `true` to lift the curated allowlist.
   - `FLUX_ENABLE_OFFLOAD` — set to `true` to fit on smaller GPUs.

### Environment variables

| Variable               | Default                                       | Effect                                                |
|------------------------|-----------------------------------------------|-------------------------------------------------------|
| `FLUX_MODEL`           | `black-forest-labs/FLUX.1-schnell`            | Default base model id for unspecified requests        |
| `HF_HOME`              | `/root/.cache/huggingface`                    | HuggingFace cache directory                           |
| `HF_TOKEN`             | —                                             | Required for `FLUX.1-dev` and other gated variants    |
| `FLUX_ALLOW_ANY`       | `false`                                       | Permit any HuggingFace repo id beyond the allowlist   |
| `FLUX_ENABLE_OFFLOAD`  | `false`                                       | Enable diffusers CPU offload (lower VRAM, slower)     |
| `PYTHONUNBUFFERED`     | `1`                                           | Flush stdout immediately for cleaner Runpod logs      |

---

## Local development

The handler has zero runtime requirements for unit testing — the test harness
mocks `diffusers`, `transformers`, `torch`, and `peft` via `sys.modules`
injection. To run the smoke tests on any machine (CPU only, no GPU, no model
downloads):

```bash
cd runpod-flux
python3 -m pip install Pillow requests
python3 test_handler.py
# ... 100+ checks ...
# ALL TESTS PASSED
```

The tests cover param validation, model + task pairing, input dispatch (single
vs batch), allowlist enforcement (with `FLUX_ALLOW_ANY` override), end-to-end
text-to-image, img2img, inpainting, both ControlNet variants, LoRA load
behavior, output format handling (PNG / JPG / WebP), seed determinism, and
per-prompt error capture in a batch.

---

## License

This worker is provided as-is. The Flux models themselves have their own
licenses:

- `FLUX.1-schnell` is released under **Apache-2.0** — free for commercial use.
- `FLUX.1-dev` and the `-Canny-dev`, `-Depth-dev`, `-Redux-dev` variants are released under the
  **FLUX.1 Non-Commercial Research License**. You may use them for research and
  personal projects but commercial use is not permitted without a separate
  agreement with Black Forest Labs. The weights are also **gated** on
  HuggingFace and require you to accept the license and provide an `HF_TOKEN`.

You are responsible for ensuring your use of any model loaded by this worker is
compliant with that model's license.

---

## Troubleshooting

**"401: Unauthorized" loading dev model.** Set `HF_TOKEN` on the worker and ensure
the token's owner has accepted the license at the model's HF page.

**Black or NaN outputs.** Almost always an fp16 overflow. Either:
- Use the default `dtype: "bf16"` (recommended for Flux), or
- Use `dtype: "fp32"` (2x slower, 2x VRAM).

**OOM on a 24 GB card.** Set `FLUX_ENABLE_OFFLOAD=true`. This shifts the text encoder
to CPU and brings VRAM into the 12-16 GB range.

**Cold start too slow.** Mount a Runpod network volume at `HF_HOME` so model weights
persist between worker boots. First boot still downloads; subsequent boots are warm.

**`max_sequence_length` ignored.** Older diffusers versions don't accept the kwarg on
some Flux pipelines. The handler probes the signature and silently drops it when
unsupported; upgrade `diffusers>=0.30.0` to get the full functionality.

**Negative prompts.** Flux pipelines in diffusers do not currently support `negative_prompt`.
The handler does not expose the kwarg; passing it in input is a no-op.
