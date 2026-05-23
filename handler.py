"""Runpod serverless handler for Flux.1 — state-of-the-art text-to-image.

Backed by `diffusers` Flux pipelines (FluxPipeline, FluxImg2ImgPipeline,
FluxInpaintPipeline, FluxControlNetPipeline). Caches one pipeline per
(model, mode, dtype) tuple so repeated calls reuse the same loaded weights.

Supports:
  - text_to_image   — pure prompt-driven generation
  - image_to_image  — init image + strength conditioning
  - inpainting      — masked region replacement
  - controlnet      — Canny or Depth ControlNet conditioning

Per-prompt error capture so a single bad prompt in a batch does not kill
the rest. Returns `{prompt, seed_used, images_b64, steps, guidance_scale,
model}` per result.
"""
from __future__ import annotations

import base64
import io
import os
import random
import re
from typing import Any, Dict, List, Optional, Tuple

import requests

try:
    import runpod
except Exception:
    runpod = None

try:
    import torch
except Exception as e:
    raise RuntimeError(
        "torch is required. Install a CUDA-enabled torch wheel."
    ) from e

try:
    import diffusers
    from diffusers import (
        FluxPipeline,
        FluxImg2ImgPipeline,
        FluxInpaintPipeline,
        FluxControlNetPipeline,
        FluxControlNetModel,
    )
except Exception as e:
    raise RuntimeError(
        "diffusers>=0.30.0 is required. `pip install diffusers>=0.30.0`"
    ) from e

try:
    import transformers
except Exception as e:
    raise RuntimeError("transformers is required.") from e

try:
    import numpy as np
    from PIL import Image
except Exception as e:
    raise RuntimeError(
        "Pillow and numpy are required for image I/O."
    ) from e




ALLOWED_MODELS = [
    "black-forest-labs/FLUX.1-schnell",
    "black-forest-labs/FLUX.1-dev",
    "black-forest-labs/FLUX.1-Canny-dev",
    "black-forest-labs/FLUX.1-Depth-dev",
    "black-forest-labs/FLUX.1-Redux-dev",
]


CONTROLNET_REPOS: Dict[str, str] = {
    "canny": "InstantX/FLUX.1-dev-Controlnet-Canny",
    "depth": "InstantX/FLUX.1-dev-Controlnet-Depth",
}


ALLOWED_TASKS = ["text_to_image", "image_to_image", "inpainting", "controlnet"]


ALLOWED_FORMATS = {"png", "jpg", "jpeg", "webp"}


ALLOWED_CONTROL_TYPES = set(CONTROLNET_REPOS.keys())


DEFAULT_MODEL = os.getenv("FLUX_MODEL", "black-forest-labs/FLUX.1-schnell")


def _truthy(v: Optional[str]) -> bool:
    return bool(v) and v.lower() in ("1", "true", "yes", "y", "on")


ALLOW_ANY_HF_MODEL = _truthy(os.getenv("FLUX_ALLOW_ANY", ""))




def _model_kind(model: str) -> str:
    """Classify the model so we can pick sensible defaults."""
    m = (model or "").lower()
    if "schnell" in m:
        return "schnell"
    return "dev"


def _defaults_for_model(model: str) -> Dict[str, Any]:
    kind = _model_kind(model)
    if kind == "schnell":
        return {
            "num_inference_steps": 4,
            "guidance_scale": 0.0,
            "max_sequence_length": 256,
        }
    return {
        "num_inference_steps": 50,
        "guidance_scale": 3.5,
        "max_sequence_length": 512,
    }




_PIPE_CACHE: Dict[Tuple[str, str, str], Any] = {}
_LORA_LOADED_FOR: Dict[int, Tuple[str, float]] = {}


def _dtype_label(dtype: Any) -> str:
    """Return a stable string label for a torch.dtype for use as a cache key."""
    return str(dtype).replace("torch.", "")


def _resolve_dtype(requested: Optional[str]) -> Any:
    """Map a user-friendly dtype string to a torch dtype.

    Flux is trained / released in bfloat16; that is the safe default on
    CUDA. fp16 tends to be unstable for Flux (text encoder + transformer
    overflow). Fall back to fp32 on CPU.
    """
    has_cuda = bool(getattr(torch, "cuda", None) and torch.cuda.is_available())
    req = (requested or "").lower().strip() or None
    if not has_cuda:
        return torch.float32
    if req in ("bf16", "bfloat16"):
        return torch.bfloat16
    if req in ("fp16", "float16", "half"):
        return torch.float16
    if req in ("fp32", "float32", "float"):
        return torch.float32
    return torch.bfloat16


def _select_device() -> str:
    if getattr(torch, "cuda", None) and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _pipeline_class_for_mode(mode: str):
    if mode == "text_to_image":
        return FluxPipeline
    if mode == "image_to_image":
        return FluxImg2ImgPipeline
    if mode == "inpainting":
        return FluxInpaintPipeline
    if mode == "controlnet":
        return FluxControlNetPipeline
    raise ValueError(f"unknown task '{mode}'. allowed: {ALLOWED_TASKS}")


def _validate_model(model: str) -> None:
    if model in ALLOWED_MODELS:
        return
    if ALLOW_ANY_HF_MODEL:
        return
    raise ValueError(
        f"unknown model '{model}'. allowed: {ALLOWED_MODELS} "
        f"(set FLUX_ALLOW_ANY=true to permit any HF id)"
    )


def _validate_control_type(control_type: str) -> None:
    if control_type not in ALLOWED_CONTROL_TYPES:
        raise ValueError(
            f"unknown control_type '{control_type}'. allowed: "
            f"{sorted(ALLOWED_CONTROL_TYPES)}"
        )


def get_pipeline(
    model: str,
    mode: str,
    dtype: Any,
    *,
    control_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Load (or return cached) Flux pipeline for the given combination.

    Returns a bundle dict: {pipe, device, dtype, model, mode, control_type?}.
    """
    _validate_model(model)
    if mode == "controlnet":
        if not control_type:
            raise ValueError(
                "task='controlnet' requires 'control_type' ('canny' or 'depth')"
            )
        _validate_control_type(control_type)

    cache_key = (model, mode, _dtype_label(dtype) + f"+{control_type or ''}")
    if cache_key in _PIPE_CACHE:
        return _PIPE_CACHE[cache_key]

    device = _select_device()
    pipe_cls = _pipeline_class_for_mode(mode)

    load_kwargs: Dict[str, Any] = {"torch_dtype": dtype}

    if mode == "controlnet":
        cn_repo = CONTROLNET_REPOS[control_type or ""]
        controlnet = FluxControlNetModel.from_pretrained(
            cn_repo, torch_dtype=dtype
        )
        pipe = pipe_cls.from_pretrained(
            model, controlnet=controlnet, **load_kwargs
        )
    else:
        pipe = pipe_cls.from_pretrained(model, **load_kwargs)

    if _truthy(os.getenv("FLUX_ENABLE_OFFLOAD", "")):
        try:
            pipe.enable_model_cpu_offload()
        except Exception:
            pipe = pipe.to(device)
    else:
        pipe = pipe.to(device)

    try:
        pipe.enable_vae_slicing()
    except Exception:
        pass
    try:
        pipe.enable_vae_tiling()
    except Exception:
        pass

    bundle: Dict[str, Any] = {
        "pipe": pipe,
        "device": device,
        "dtype": dtype,
        "model": model,
        "mode": mode,
        "control_type": control_type,
    }
    _PIPE_CACHE[cache_key] = bundle
    return bundle




def maybe_load_lora(
    pipe: Any, lora_url: Optional[str], lora_scale: float
) -> Optional[str]:
    """Load a LoRA into the pipeline if `lora_url` is given.

    Accepts either a HuggingFace repo id (e.g. `org/lora-name`) or a direct
    URL to a `.safetensors` file. Skips reload when the same (url, scale)
    is already active on this pipeline instance.
    """
    if not lora_url:
        pid = id(pipe)
        if pid in _LORA_LOADED_FOR:
            try:
                pipe.unload_lora_weights()
            except Exception:
                pass
            _LORA_LOADED_FOR.pop(pid, None)
        return None

    pid = id(pipe)
    cur = _LORA_LOADED_FOR.get(pid)
    if cur == (lora_url, float(lora_scale)):
        return lora_url

    if cur is not None:
        try:
            pipe.unload_lora_weights()
        except Exception:
            pass

    if lora_url.startswith("http://") or lora_url.startswith("https://"):
        path = _download_to_tmp(lora_url, suffix=".safetensors")
        try:
            pipe.load_lora_weights(path)
        except Exception as e:
            raise RuntimeError(f"failed to load LoRA from URL: {e}") from e
    else:
        try:
            pipe.load_lora_weights(lora_url)
        except Exception as e:
            raise RuntimeError(f"failed to load LoRA repo: {e}") from e

    try:
        pipe.fuse_lora(lora_scale=float(lora_scale))
    except Exception:
        try:
            pipe.set_adapters(["default"], adapter_weights=[float(lora_scale)])
        except Exception:
            pass

    _LORA_LOADED_FOR[pid] = (lora_url, float(lora_scale))
    return lora_url




_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.+)$", re.IGNORECASE | re.DOTALL)


def download_bytes(url: str, timeout: int = 120) -> bytes:
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.content


def _download_to_tmp(url: str, suffix: str = "") -> str:
    import tempfile

    data = download_bytes(url)
    fd, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    return path


def decode_image_b64(s: str) -> bytes:
    if not isinstance(s, str) or not s:
        raise ValueError("image base64 data must be a non-empty string")
    m = _DATA_URI_RE.match(s.strip())
    payload = m.group(2) if m else s
    payload = "".join(payload.split())
    try:
        return base64.b64decode(payload, validate=False)
    except Exception as e:
        raise ValueError(f"invalid base64 image data: {e}") from e


def _resolve_image_input(
    inp: Dict[str, Any], url_key: str, b64_key: str
) -> Optional[Image.Image]:
    """Return a PIL.Image from matching url/b64 keys, or None if neither set."""
    url = inp.get(url_key)
    b64 = inp.get(b64_key)
    if isinstance(url, str) and url:
        data = download_bytes(url)
    elif isinstance(b64, str) and b64:
        data = decode_image_b64(b64)
    else:
        return None
    with Image.open(io.BytesIO(data)) as im:
        return im.convert("RGB")


def _resolve_mask(inp: Dict[str, Any]) -> Optional[Image.Image]:
    """Mask is converted to L (single channel)."""
    url = inp.get("mask_image_url")
    b64 = inp.get("mask_image_b64")
    if isinstance(url, str) and url:
        data = download_bytes(url)
    elif isinstance(b64, str) and b64:
        data = decode_image_b64(b64)
    else:
        return None
    with Image.open(io.BytesIO(data)) as im:
        return im.convert("L")


def _resolve_control_image(inp: Dict[str, Any]) -> Optional[Image.Image]:
    """Resolve the control image (canny/depth map) for ControlNet conditioning."""
    url = inp.get("control_image_url") or inp.get("control_image")
    b64 = inp.get("control_image_b64")
    if isinstance(url, str) and url and (
        url.startswith("http://") or url.startswith("https://")
    ):
        data = download_bytes(url)
    elif isinstance(b64, str) and b64:
        data = decode_image_b64(b64)
    elif isinstance(url, str) and url:
        data = decode_image_b64(url)
    else:
        return None
    with Image.open(io.BytesIO(data)) as im:
        return im.convert("RGB")




def encode_pil(
    img: Image.Image, fmt: str, jpeg_quality: int = 95
) -> Tuple[bytes, str]:
    fmt = (fmt or "png").lower()
    if fmt == "jpeg":
        fmt = "jpg"
    if fmt not in ALLOWED_FORMATS:
        raise ValueError(
            f"unsupported output_format '{fmt}'. allowed: "
            f"{sorted(ALLOWED_FORMATS)}"
        )
    buf = io.BytesIO()
    if fmt == "png":
        img.save(buf, format="PNG", optimize=False)
        return buf.getvalue(), "image/png"
    if fmt == "webp":
        img.save(buf, format="WEBP", quality=int(jpeg_quality), lossless=False)
        return buf.getvalue(), "image/webp"
    rgb = img.convert("RGB") if img.mode != "RGB" else img
    rgb.save(buf, format="JPEG", quality=int(jpeg_quality), optimize=True)
    return buf.getvalue(), "image/jpeg"


def encode_b64(img: Image.Image, fmt: str, jpeg_quality: int) -> str:
    data, _mime = encode_pil(img, fmt, jpeg_quality)
    return base64.b64encode(data).decode("ascii")




def collect_prompts(inp: Dict[str, Any]) -> List[str]:
    """Return non-empty prompt strings; `prompts` list overrides single `prompt`."""
    prompts: List[str] = []
    if isinstance(inp.get("prompts"), list):
        for p in inp["prompts"]:
            if isinstance(p, str) and p.strip():
                prompts.append(p)
    elif isinstance(inp.get("prompt"), str) and inp["prompt"].strip():
        prompts.append(inp["prompt"])
    return prompts




def _make_generator(device: str, seed: Optional[int]) -> Tuple[Any, int]:
    """Build a torch.Generator on the right device with `seed`.

    If `seed` is None, pick a random one and surface it so callers can
    reproduce.
    """
    if seed is None:
        seed = random.randint(0, 2**31 - 1)
    seed = int(seed)
    if device.startswith("cuda"):
        try:
            g = torch.Generator(device=device).manual_seed(seed)
        except Exception:
            g = torch.Generator().manual_seed(seed)
    else:
        g = torch.Generator().manual_seed(seed)
    return g, seed


def _supports_kwarg(fn: Any, name: str) -> bool:
    """Best-effort signature check — falls back to True (rely on try/except)."""
    try:
        import inspect

        sig = inspect.signature(fn)
        return name in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except Exception:
        return True


def _run_pipeline(
    pipe: Any,
    mode: str,
    prompt: str,
    *,
    width: int,
    height: int,
    num_inference_steps: int,
    guidance_scale: float,
    num_images_per_prompt: int,
    generator: Any,
    max_sequence_length: int,
    init_image: Optional[Image.Image],
    mask_image: Optional[Image.Image],
    control_image: Optional[Image.Image],
    strength: Optional[float],
    controlnet_conditioning_scale: Optional[float],
) -> List[Image.Image]:
    """Dispatch to the right Flux pipeline call shape."""
    kwargs: Dict[str, Any] = {
        "prompt": prompt,
        "num_inference_steps": int(num_inference_steps),
        "guidance_scale": float(guidance_scale),
        "num_images_per_prompt": int(num_images_per_prompt),
        "generator": generator,
    }

    if _supports_kwarg(pipe.__call__, "max_sequence_length"):
        kwargs["max_sequence_length"] = int(max_sequence_length)

    if mode == "text_to_image":
        kwargs["width"] = int(width)
        kwargs["height"] = int(height)
    elif mode == "image_to_image":
        if init_image is None:
            raise ValueError(
                "image_to_image requires init_image_url or init_image_b64"
            )
        kwargs["image"] = init_image
        if strength is not None:
            kwargs["strength"] = float(strength)
    elif mode == "inpainting":
        if init_image is None:
            raise ValueError(
                "inpainting requires init_image_url or init_image_b64"
            )
        if mask_image is None:
            raise ValueError(
                "inpainting requires mask_image_url or mask_image_b64"
            )
        kwargs["image"] = init_image
        kwargs["mask_image"] = mask_image
        kwargs["width"] = int(width)
        kwargs["height"] = int(height)
        if strength is not None:
            kwargs["strength"] = float(strength)
    elif mode == "controlnet":
        if control_image is None:
            raise ValueError(
                "controlnet requires control_image_url or control_image_b64"
            )
        kwargs["control_image"] = control_image
        kwargs["width"] = int(width)
        kwargs["height"] = int(height)
        if controlnet_conditioning_scale is not None:
            kwargs["controlnet_conditioning_scale"] = float(
                controlnet_conditioning_scale
            )
    else:
        raise ValueError(f"unknown mode '{mode}'")

    out = pipe(**kwargs)
    images = getattr(out, "images", None)
    if not images:
        raise RuntimeError("pipeline returned no images")
    return list(images)


def process_prompt(
    bundle: Dict[str, Any],
    prompt: str,
    mode: str,
    cfg: Dict[str, Any],
    init_image: Optional[Image.Image],
    mask_image: Optional[Image.Image],
    control_image: Optional[Image.Image],
) -> Dict[str, Any]:
    pipe = bundle["pipe"]
    device = bundle["device"]
    model = bundle["model"]

    seed_in = cfg.get("seed")
    seed_in = None if seed_in in (None, "", "random") else seed_in
    generator, seed_used = _make_generator(device, seed_in)

    width = int(cfg.get("width", 1024))
    height = int(cfg.get("height", 1024))
    steps = int(cfg["num_inference_steps"])
    guidance = float(cfg["guidance_scale"])
    n_per = int(cfg.get("num_images_per_prompt", 1))
    strength = cfg.get("strength")
    max_seq = int(cfg.get("max_sequence_length", 256))
    cond_scale = cfg.get("controlnet_conditioning_scale")

    images = _run_pipeline(
        pipe,
        mode,
        prompt,
        width=width,
        height=height,
        num_inference_steps=steps,
        guidance_scale=guidance,
        num_images_per_prompt=n_per,
        generator=generator,
        max_sequence_length=max_seq,
        init_image=init_image,
        mask_image=mask_image,
        control_image=control_image,
        strength=strength,
        controlnet_conditioning_scale=cond_scale,
    )

    out_format = str(cfg.get("output_format", "png")).lower()
    jpeg_quality = int(cfg.get("jpeg_quality", 95))
    images_b64 = [encode_b64(img, out_format, jpeg_quality) for img in images]

    return {
        "prompt": prompt,
        "seed_used": seed_used,
        "images_b64": images_b64,
        "steps": steps,
        "guidance_scale": guidance,
        "model": model,
    }




def handler(event: Dict[str, Any]) -> Dict[str, Any]:
    inp = event.get("input") or {}

    prompts = collect_prompts(inp)
    if not prompts:
        return {"error": "Missing 'prompt' or 'prompts' in input."}

    task = inp.get("task", "text_to_image")
    if task not in ALLOWED_TASKS:
        return {
            "error": f"unknown task '{task}'. allowed: {ALLOWED_TASKS}"
        }

    model = inp.get("model", DEFAULT_MODEL)
    if model not in ALLOWED_MODELS and not ALLOW_ANY_HF_MODEL:
        return {
            "error": (
                f"unknown model '{model}'. allowed: {ALLOWED_MODELS} "
                f"(set FLUX_ALLOW_ANY=true to permit any HF id)"
            )
        }

    md = _defaults_for_model(model)

    output_format = str(inp.get("output_format", "png")).lower()
    if output_format == "jpeg":
        output_format = "jpg"
    if output_format not in ALLOWED_FORMATS:
        return {
            "error": (
                f"unknown output_format '{output_format}'. allowed: "
                f"{sorted(ALLOWED_FORMATS)}"
            )
        }

    dtype = _resolve_dtype(inp.get("dtype"))

    control_type: Optional[str] = None
    if task == "controlnet":
        control_type = str(
            inp.get("control_type", "canny") or "canny"
        ).lower().strip()
        if control_type not in ALLOWED_CONTROL_TYPES:
            return {
                "error": (
                    f"unknown control_type '{control_type}'. allowed: "
                    f"{sorted(ALLOWED_CONTROL_TYPES)}"
                )
            }

    try:
        bundle = get_pipeline(model, task, dtype, control_type=control_type)
    except Exception as e:
        return {"error": f"pipeline load failed: {e}"}

    lora_url = inp.get("lora_url")
    lora_scale = float(inp.get("lora_scale", 1.0))
    try:
        maybe_load_lora(bundle["pipe"], lora_url, lora_scale)
    except Exception as e:
        return {"error": f"lora load failed: {e}"}

    init_image: Optional[Image.Image] = None
    mask_image: Optional[Image.Image] = None
    control_image: Optional[Image.Image] = None
    try:
        if task in ("image_to_image", "inpainting"):
            init_image = _resolve_image_input(
                inp, "init_image_url", "init_image_b64"
            )
            if init_image is None:
                return {
                    "error": (
                        f"{task} requires 'init_image_url' or 'init_image_b64'."
                    )
                }
        if task == "inpainting":
            mask_image = _resolve_mask(inp)
            if mask_image is None:
                return {
                    "error": (
                        "inpainting requires 'mask_image_url' or "
                        "'mask_image_b64'."
                    )
                }
        if task == "controlnet":
            control_image = _resolve_control_image(inp)
            if control_image is None:
                return {
                    "error": (
                        "controlnet requires 'control_image_url' or "
                        "'control_image_b64'."
                    )
                }
    except Exception as e:
        return {"error": f"image input failed: {e}"}

    cfg: Dict[str, Any] = {
        "seed": inp.get("seed"),
        "width": inp.get("width", 1024),
        "height": inp.get("height", 1024),
        "num_inference_steps": int(
            inp.get("num_inference_steps", md["num_inference_steps"])
        ),
        "guidance_scale": float(
            inp.get("guidance_scale", md["guidance_scale"])
        ),
        "max_sequence_length": int(
            inp.get("max_sequence_length", md["max_sequence_length"])
        ),
        "num_images_per_prompt": int(inp.get("num_images_per_prompt", 1)),
        "strength": inp.get("strength"),
        "controlnet_conditioning_scale": (
            float(inp.get("controlnet_conditioning_scale", 0.6))
            if task == "controlnet"
            else None
        ),
        "output_format": output_format,
        "jpeg_quality": inp.get("jpeg_quality", 95),
    }

    results: List[Dict[str, Any]] = []
    for prompt in prompts:
        try:
            r = process_prompt(
                bundle,
                prompt,
                task,
                cfg,
                init_image,
                mask_image,
                control_image,
            )
        except Exception as e:
            r = {
                "prompt": prompt,
                "error": str(e),
                "model": model,
                "steps": cfg["num_inference_steps"],
                "guidance_scale": cfg["guidance_scale"],
            }
        results.append(r)

    return {
        "results": results,
        "model": model,
        "task": task,
        "count": len(results),
        "lora_url": lora_url,
        "lora_scale": lora_scale if lora_url else None,
        "dtype": _dtype_label(dtype),
        "control_type": control_type,
        "defaults": {
            "output_format": output_format,
            "jpeg_quality": cfg["jpeg_quality"],
            "num_images_per_prompt": cfg["num_images_per_prompt"],
            "num_inference_steps": cfg["num_inference_steps"],
            "guidance_scale": cfg["guidance_scale"],
            "max_sequence_length": cfg["max_sequence_length"],
            "width": cfg["width"],
            "height": cfg["height"],
        },
    }




if runpod is not None:
    runpod.serverless.start({"handler": handler})


if __name__ == "__main__":
    if runpod is None:
        raise RuntimeError(
            "runpod is not installed; cannot start serverless worker."
        )
