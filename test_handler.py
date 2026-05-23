"""Smoke tests for handler.py — runnable WITHOUT diffusers / transformers / torch.

Strategy:
  - Inject fake `torch`, `diffusers`, `transformers`, `peft`, and `runpod`
    modules into sys.modules BEFORE importing the handler. The fakes provide
    just enough surface area for the handler to load and run end-to-end.
  - Fake pipelines accept the documented kwargs and return small real PIL
    images so the wrapping logic, LoRA load, seed handling, dispatch by
    task, and output encoding are exercised — without any GPU or model
    downloads.

Run with:
    python3 test_handler.py

Expected to end with "ALL TESTS PASSED".
"""
from __future__ import annotations

import base64
import io
import os
import sys
import time
import traceback
import types
from typing import Any, Dict, List, Optional




def _install_fake_torch() -> None:
    torch_mod = types.ModuleType("torch")

    class _Generator:
        def __init__(self, device: Optional[str] = None):
            self.device = device or "cpu"
            self._seed = 0

        def manual_seed(self, seed: int) -> "_Generator":
            self._seed = int(seed)
            return self

    class _Cuda:
        @staticmethod
        def is_available() -> bool:
            return False

    backends = types.SimpleNamespace()

    torch_mod.Generator = _Generator
    torch_mod.cuda = _Cuda()
    torch_mod.backends = backends
    torch_mod.float16 = "float16"
    torch_mod.float32 = "float32"
    torch_mod.bfloat16 = "bfloat16"

    class dtype:
        pass

    torch_mod.dtype = dtype
    sys.modules["torch"] = torch_mod




def _install_fake_transformers() -> None:
    mod = types.ModuleType("transformers")
    mod.__version__ = "0.0.0-fake"
    sys.modules["transformers"] = mod


def _install_fake_peft() -> None:
    mod = types.ModuleType("peft")
    mod.__version__ = "0.0.0-fake"
    sys.modules["peft"] = mod




_FAKE_DIFFUSERS_CALLS: Dict[str, List[Any]] = {
    "from_pretrained": [],
    "pipe_call": [],
    "load_lora_weights": [],
    "unload_lora_weights": [],
    "fuse_lora": [],
    "set_adapters": [],
    "controlnet_from_pretrained": [],
}


def _make_pil_white(width: int, height: int):
    from PIL import Image

    return Image.new("RGB", (int(width), int(height)), (200, 220, 250))


class _FakeOutput:
    def __init__(self, images: List[Any]):
        self.images = images


class _FakeControlNetModel:
    def __init__(self, repo: str, dtype: Any):
        self.repo = repo
        self.dtype = dtype

    @classmethod
    def from_pretrained(cls, repo: str, **kwargs):
        _FAKE_DIFFUSERS_CALLS["controlnet_from_pretrained"].append(
            {"repo": repo, "kwargs": kwargs}
        )
        return cls(repo, kwargs.get("torch_dtype"))


class _BaseFakePipeline:
    """Common fake pipeline behavior: lora hooks, callable returning images."""

    PIPE_TYPE = "base"

    def __init__(self, model: str, dtype: Any, controlnet: Any = None):
        self.model = model
        self.dtype = dtype
        self.controlnet = controlnet
        self._device = "cpu"
        self._loras: List[str] = []

    @classmethod
    def from_pretrained(cls, model_id: str, **kwargs):
        _FAKE_DIFFUSERS_CALLS["from_pretrained"].append(
            {"cls": cls.__name__, "model": model_id, "kwargs": list(kwargs.keys())}
        )
        return cls(
            model_id,
            kwargs.get("torch_dtype"),
            controlnet=kwargs.get("controlnet"),
        )

    def to(self, device: str):
        self._device = device
        return self

    def enable_vae_slicing(self):
        return None

    def enable_vae_tiling(self):
        return None

    def enable_model_cpu_offload(self):
        self._device = "cuda"
        return None

    def load_lora_weights(self, path_or_repo: str, **kw):
        _FAKE_DIFFUSERS_CALLS["load_lora_weights"].append(path_or_repo)
        self._loras.append(path_or_repo)

    def unload_lora_weights(self):
        _FAKE_DIFFUSERS_CALLS["unload_lora_weights"].append(True)
        self._loras.clear()

    def fuse_lora(self, lora_scale: float = 1.0):
        _FAKE_DIFFUSERS_CALLS["fuse_lora"].append(lora_scale)

    def set_adapters(self, names, adapter_weights=None):
        _FAKE_DIFFUSERS_CALLS["set_adapters"].append((names, adapter_weights))

    def __call__(self, **kwargs):
        _FAKE_DIFFUSERS_CALLS["pipe_call"].append(
            {
                "cls": type(self).__name__,
                "kwargs": {
                    k: kwargs.get(k)
                    for k in (
                        "prompt",
                        "num_inference_steps",
                        "guidance_scale",
                        "num_images_per_prompt",
                        "width",
                        "height",
                        "strength",
                        "max_sequence_length",
                        "controlnet_conditioning_scale",
                    )
                },
                "has_image": "image" in kwargs and kwargs["image"] is not None,
                "has_mask": "mask_image" in kwargs and kwargs["mask_image"] is not None,
                "has_control_image": (
                    "control_image" in kwargs and kwargs["control_image"] is not None
                ),
            }
        )

        width = int(kwargs.get("width") or 1024)
        height = int(kwargs.get("height") or 1024)
        n = int(kwargs.get("num_images_per_prompt") or 1)

        for key in ("image", "control_image"):
            v = kwargs.get(key)
            if v is not None and not kwargs.get("width"):
                try:
                    if hasattr(v, "size"):
                        width, height = v.size
                    elif isinstance(v, list) and v and hasattr(v[0], "size"):
                        width, height = v[0].size
                except Exception:
                    pass

        images = [_make_pil_white(width, height) for _ in range(n)]
        return _FakeOutput(images)


class _FakeFluxPipeline(_BaseFakePipeline):
    PIPE_TYPE = "text_to_image"


class _FakeFluxImg2ImgPipeline(_BaseFakePipeline):
    PIPE_TYPE = "image_to_image"


class _FakeFluxInpaintPipeline(_BaseFakePipeline):
    PIPE_TYPE = "inpainting"


class _FakeFluxControlNetPipeline(_BaseFakePipeline):
    PIPE_TYPE = "controlnet"


def _install_fake_diffusers() -> None:
    mod = types.ModuleType("diffusers")
    mod.FluxPipeline = _FakeFluxPipeline
    mod.FluxImg2ImgPipeline = _FakeFluxImg2ImgPipeline
    mod.FluxInpaintPipeline = _FakeFluxInpaintPipeline
    mod.FluxControlNetPipeline = _FakeFluxControlNetPipeline
    mod.FluxControlNetModel = _FakeControlNetModel
    mod.__version__ = "0.30.0-fake"
    sys.modules["diffusers"] = mod




def _install_fake_runpod() -> None:
    if "runpod" in sys.modules:
        return
    rp = types.ModuleType("runpod")
    serverless = types.ModuleType("runpod.serverless")

    def _start(_cfg):
        return None

    serverless.start = _start
    rp.serverless = serverless
    sys.modules["runpod"] = rp
    sys.modules["runpod.serverless"] = serverless


_install_fake_torch()
_install_fake_transformers()
_install_fake_peft()
_install_fake_diffusers()
_install_fake_runpod()


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import handler as H




_FAILURES: List[str] = []


def _section(title: str) -> None:
    print(f"\n=== {title} ===")


def _check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"  PASS {name}")
    else:
        msg = f"  FAIL {name}: {detail}" if detail else f"  FAIL {name}"
        print(msg)
        _FAILURES.append(name)


def _reset_caches() -> None:
    H._PIPE_CACHE.clear()
    H._LORA_LOADED_FOR.clear()
    for k in _FAKE_DIFFUSERS_CALLS:
        _FAKE_DIFFUSERS_CALLS[k].clear()


def _b64_png(width: int = 64, height: int = 64, color=(120, 80, 200)) -> str:
    from PIL import Image

    im = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")




def test_constants_present():
    _section("constants — allowed lists exposed")
    _check(
        "ALLOWED_MODELS has 5",
        isinstance(H.ALLOWED_MODELS, list) and len(H.ALLOWED_MODELS) == 5,
        str(H.ALLOWED_MODELS),
    )
    _check(
        "schnell in ALLOWED_MODELS",
        "black-forest-labs/FLUX.1-schnell" in H.ALLOWED_MODELS,
    )
    _check(
        "dev in ALLOWED_MODELS",
        "black-forest-labs/FLUX.1-dev" in H.ALLOWED_MODELS,
    )
    _check(
        "ALLOWED_TASKS has 4",
        len(H.ALLOWED_TASKS) == 4,
        str(H.ALLOWED_TASKS),
    )
    _check(
        "ALLOWED_TASKS includes controlnet",
        "controlnet" in H.ALLOWED_TASKS,
    )
    _check("ALLOWED_FORMATS includes png", "png" in H.ALLOWED_FORMATS)
    _check(
        "ALLOWED_CONTROL_TYPES has canny+depth",
        H.ALLOWED_CONTROL_TYPES == {"canny", "depth"},
        str(H.ALLOWED_CONTROL_TYPES),
    )


def test_defaults_by_model():
    _section("per-model defaults — schnell vs dev")
    sch = H._defaults_for_model("black-forest-labs/FLUX.1-schnell")
    dev = H._defaults_for_model("black-forest-labs/FLUX.1-dev")
    _check("schnell steps == 4", sch["num_inference_steps"] == 4, str(sch))
    _check("schnell guidance == 0.0", sch["guidance_scale"] == 0.0, str(sch))
    _check("schnell max_seq == 256", sch["max_sequence_length"] == 256, str(sch))
    _check("dev steps == 50", dev["num_inference_steps"] == 50, str(dev))
    _check("dev guidance == 3.5", dev["guidance_scale"] == 3.5, str(dev))
    _check("dev max_seq == 512", dev["max_sequence_length"] == 512, str(dev))


def test_collect_prompts():
    _section("collect_prompts — string vs list")
    _check(
        "single prompt",
        H.collect_prompts({"prompt": "hello"}) == ["hello"],
    )
    _check(
        "prompts list (3)",
        H.collect_prompts({"prompts": ["a", "b", "c"]}) == ["a", "b", "c"],
    )
    _check("empty inputs -> []", H.collect_prompts({}) == [])
    _check(
        "empty-string prompt filtered",
        H.collect_prompts({"prompt": "   "}) == [],
    )
    _check(
        "prompts list skips blanks",
        H.collect_prompts({"prompts": ["x", "", "y", "  "]}) == ["x", "y"],
    )
    _check(
        "prompts list wins over prompt",
        H.collect_prompts({"prompt": "single", "prompts": ["a", "b"]}) == ["a", "b"],
    )


def test_handler_missing_input():
    _section("handler — missing prompt returns error")
    _reset_caches()
    out = H.handler({"input": {}})
    _check("error key present", "error" in out, str(out))
    _check(
        "error mentions prompt",
        "prompt" in out.get("error", "").lower(),
        out.get("error", ""),
    )


def test_handler_unknown_model():
    _section("handler — unknown model rejected (no env override)")
    _reset_caches()
    H.ALLOW_ANY_HF_MODEL = False
    out = H.handler(
        {"input": {"prompt": "x", "model": "evil/not-a-model"}}
    )
    _check("error key present", "error" in out, str(out))
    _check(
        "error mentions model",
        "model" in out.get("error", "").lower(),
        out.get("error", ""),
    )


def test_handler_allow_any_model():
    _section("handler — FLUX_ALLOW_ANY permits any HF id")
    _reset_caches()
    original = H.ALLOW_ANY_HF_MODEL
    H.ALLOW_ANY_HF_MODEL = True
    try:
        out = H.handler(
            {
                "input": {
                    "prompt": "x",
                    "model": "someorg/some-flux-fork",
                    "width": 64,
                    "height": 64,
                    "seed": 1,
                }
            }
        )
        _check("no error", "error" not in out, str(out)[:300])
        _check(
            "model echoed",
            out.get("model") == "someorg/some-flux-fork",
            str(out.get("model")),
        )
    finally:
        H.ALLOW_ANY_HF_MODEL = original


def test_handler_unknown_task():
    _section("handler — unknown task rejected")
    _reset_caches()
    out = H.handler({"input": {"prompt": "x", "task": "stretch_to_image"}})
    _check("error present", "error" in out, str(out))
    _check(
        "error mentions task",
        "task" in out.get("error", "").lower(),
        out.get("error", ""),
    )


def test_handler_unknown_format():
    _section("handler — unknown output_format rejected")
    _reset_caches()
    out = H.handler(
        {"input": {"prompt": "x", "output_format": "tiff"}}
    )
    _check("error present", "error" in out, str(out))
    _check(
        "error mentions output_format",
        "output_format" in out.get("error", "").lower(),
        out.get("error", ""),
    )


def test_text_to_image_end_to_end():
    _section("end-to-end — text_to_image (schnell)")
    _reset_caches()
    out = H.handler(
        {
            "input": {
                "prompt": "a cat painted in the style of monet",
                "width": 512,
                "height": 512,
                "seed": 1234,
            }
        }
    )

    _check("results length 1", len(out.get("results", [])) == 1, str(out)[:300])
    r = out["results"][0]
    _check("no top-level error", "error" not in out, str(out)[:300])
    _check("no per-prompt error", "error" not in r, str(r)[:300])
    _check(
        "images_b64 non-empty",
        isinstance(r.get("images_b64"), list) and len(r["images_b64"]) >= 1,
    )
    _check(
        "prompt echoed",
        r.get("prompt") == "a cat painted in the style of monet",
    )
    _check("seed_used == 1234", r.get("seed_used") == 1234, str(r.get("seed_used")))
    _check(
        "schnell defaults applied (steps=4)",
        r.get("steps") == 4,
        str(r.get("steps")),
    )
    _check(
        "schnell defaults applied (guidance=0.0)",
        r.get("guidance_scale") == 0.0,
        str(r.get("guidance_scale")),
    )
    _check("model echoed", r.get("model") == H.DEFAULT_MODEL, str(r.get("model")))
    _check("count == 1", out.get("count") == 1)

    from PIL import Image

    decoded = base64.b64decode(r["images_b64"][0])
    with Image.open(io.BytesIO(decoded)) as im:
        _check(
            "decoded image size 512x512",
            im.size == (512, 512),
            str(im.size),
        )


def test_text_to_image_dev_defaults():
    _section("end-to-end — text_to_image (dev defaults applied)")
    _reset_caches()
    out = H.handler(
        {
            "input": {
                "prompt": "porcelain teacup, space",
                "model": "black-forest-labs/FLUX.1-dev",
                "width": 256,
                "height": 256,
                "seed": 7,
            }
        }
    )
    r = out["results"][0]
    _check("no error", "error" not in out, str(out)[:300])
    _check(
        "dev defaults applied (steps=50)",
        r.get("steps") == 50,
        str(r.get("steps")),
    )
    _check(
        "dev defaults applied (guidance=3.5)",
        r.get("guidance_scale") == 3.5,
        str(r.get("guidance_scale")),
    )
    _check(
        "dev defaults applied (max_seq=512)",
        out.get("defaults", {}).get("max_sequence_length") == 512,
        str(out.get("defaults", {})),
    )


def test_batch_prompts():
    _section("end-to-end — batch prompts")
    _reset_caches()
    out = H.handler(
        {
            "input": {
                "prompts": ["foo", "bar", "baz"],
                "width": 256,
                "height": 256,
                "seed": 7,
            }
        }
    )
    _check(
        "three results",
        len(out.get("results", [])) == 3,
        str(len(out.get("results", []))),
    )
    for i, r in enumerate(out["results"]):
        _check(
            f"result[{i}] has images_b64",
            isinstance(r.get("images_b64"), list) and len(r["images_b64"]) == 1,
            str(r),
        )
    seeds = [r.get("seed_used") for r in out["results"]]
    _check("all seeds == 7 (broadcast)", seeds == [7, 7, 7], str(seeds))


def test_num_images_per_prompt():
    _section("num_images_per_prompt > 1")
    _reset_caches()
    out = H.handler(
        {
            "input": {
                "prompt": "anything",
                "num_images_per_prompt": 3,
                "width": 256,
                "height": 256,
                "seed": 99,
            }
        }
    )
    r = out["results"][0]
    _check(
        "3 images returned per prompt",
        len(r.get("images_b64", [])) == 3,
        str(len(r.get("images_b64", []))),
    )


def test_image_to_image():
    _section("end-to-end — image_to_image with fake init image")
    _reset_caches()
    init_b64 = _b64_png(64, 64)
    out = H.handler(
        {
            "input": {
                "task": "image_to_image",
                "prompt": "turn this into a watercolor",
                "init_image_b64": init_b64,
                "strength": 0.6,
                "seed": 1,
            }
        }
    )
    _check("no error", "error" not in out, str(out)[:300])
    r = out["results"][0]
    _check(
        "task echoed at top-level",
        out.get("task") == "image_to_image",
        str(out.get("task")),
    )
    _check(
        "images_b64 present",
        len(r.get("images_b64", [])) == 1,
        str(r.get("images_b64", [])),
    )

    pipe_calls = _FAKE_DIFFUSERS_CALLS["pipe_call"]
    _check("pipeline called once", len(pipe_calls) == 1, str(len(pipe_calls)))
    _check(
        "strength forwarded",
        pipe_calls[0]["kwargs"].get("strength") == 0.6,
        str(pipe_calls[0]),
    )
    _check(
        "init image passed",
        pipe_calls[0]["has_image"] is True,
        str(pipe_calls[0]),
    )


def test_inpainting():
    _section("end-to-end — inpainting with fake init + mask")
    _reset_caches()
    init_b64 = _b64_png(64, 64, (255, 0, 0))
    mask_b64 = _b64_png(64, 64, (0, 0, 0))
    out = H.handler(
        {
            "input": {
                "task": "inpainting",
                "prompt": "replace with a red apple",
                "init_image_b64": init_b64,
                "mask_image_b64": mask_b64,
                "width": 64,
                "height": 64,
                "seed": 1,
            }
        }
    )
    _check("no error", "error" not in out, str(out)[:300])
    r = out["results"][0]
    _check(
        "task echoed at top-level",
        out.get("task") == "inpainting",
        str(out.get("task")),
    )
    _check("images_b64 present", len(r.get("images_b64", [])) == 1)

    pipe_calls = _FAKE_DIFFUSERS_CALLS["pipe_call"]
    _check(
        "init image + mask passed",
        pipe_calls[0]["has_image"] is True and pipe_calls[0]["has_mask"] is True,
        str(pipe_calls[0]),
    )


def test_inpainting_missing_mask():
    _section("inpainting — missing mask returns error")
    _reset_caches()
    init_b64 = _b64_png(32, 32)
    out = H.handler(
        {
            "input": {
                "task": "inpainting",
                "prompt": "x",
                "init_image_b64": init_b64,
            }
        }
    )
    _check("error present", "error" in out, str(out))
    _check(
        "error mentions mask",
        "mask" in out.get("error", "").lower(),
        out.get("error", ""),
    )


def test_img2img_missing_init():
    _section("img2img — missing init image returns error")
    _reset_caches()
    out = H.handler(
        {
            "input": {
                "task": "image_to_image",
                "prompt": "x",
            }
        }
    )
    _check("error present", "error" in out, str(out))
    _check(
        "error mentions init_image",
        "init_image" in out.get("error", "").lower(),
        out.get("error", ""),
    )


def test_controlnet_canny():
    _section("end-to-end — controlnet (canny)")
    _reset_caches()
    ctrl_b64 = _b64_png(64, 64, (255, 255, 255))
    out = H.handler(
        {
            "input": {
                "task": "controlnet",
                "control_type": "canny",
                "prompt": "a futuristic city",
                "model": "black-forest-labs/FLUX.1-dev",
                "control_image_b64": ctrl_b64,
                "controlnet_conditioning_scale": 0.6,
                "width": 64,
                "height": 64,
                "seed": 5,
            }
        }
    )
    _check("no error", "error" not in out, str(out)[:300])
    r = out["results"][0]
    _check(
        "control_type echoed",
        out.get("control_type") == "canny",
        str(out.get("control_type")),
    )
    _check(
        "controlnet weights loaded",
        len(_FAKE_DIFFUSERS_CALLS["controlnet_from_pretrained"]) == 1,
        str(_FAKE_DIFFUSERS_CALLS["controlnet_from_pretrained"]),
    )
    _check(
        "controlnet weights repo is canny",
        _FAKE_DIFFUSERS_CALLS["controlnet_from_pretrained"][0]["repo"]
        == H.CONTROLNET_REPOS["canny"],
        str(_FAKE_DIFFUSERS_CALLS["controlnet_from_pretrained"][0]),
    )
    pipe_calls = _FAKE_DIFFUSERS_CALLS["pipe_call"]
    _check(
        "control_image passed to pipeline",
        pipe_calls[0]["has_control_image"] is True,
        str(pipe_calls[0]),
    )
    _check(
        "conditioning scale forwarded",
        pipe_calls[0]["kwargs"].get("controlnet_conditioning_scale") == 0.6,
        str(pipe_calls[0]),
    )
    _check("images_b64 present", len(r.get("images_b64", [])) == 1)


def test_controlnet_depth():
    _section("end-to-end — controlnet (depth)")
    _reset_caches()
    ctrl_b64 = _b64_png(64, 64, (10, 200, 10))
    out = H.handler(
        {
            "input": {
                "task": "controlnet",
                "control_type": "depth",
                "prompt": "a moss-covered temple",
                "model": "black-forest-labs/FLUX.1-dev",
                "control_image_b64": ctrl_b64,
                "width": 64,
                "height": 64,
                "seed": 23,
            }
        }
    )
    _check("no error", "error" not in out, str(out)[:300])
    _check(
        "control_type echoed",
        out.get("control_type") == "depth",
        str(out.get("control_type")),
    )
    _check(
        "controlnet weights repo is depth",
        _FAKE_DIFFUSERS_CALLS["controlnet_from_pretrained"][0]["repo"]
        == H.CONTROLNET_REPOS["depth"],
        str(_FAKE_DIFFUSERS_CALLS["controlnet_from_pretrained"][0]),
    )


def test_controlnet_bad_control_type():
    _section("controlnet — unknown control_type rejected")
    _reset_caches()
    ctrl_b64 = _b64_png(32, 32)
    out = H.handler(
        {
            "input": {
                "task": "controlnet",
                "control_type": "openpose",
                "prompt": "x",
                "control_image_b64": ctrl_b64,
            }
        }
    )
    _check("error present", "error" in out, str(out))
    _check(
        "error mentions control_type",
        "control_type" in out.get("error", "").lower(),
        out.get("error", ""),
    )


def test_controlnet_missing_image():
    _section("controlnet — missing control image returns error")
    _reset_caches()
    out = H.handler(
        {
            "input": {
                "task": "controlnet",
                "control_type": "canny",
                "prompt": "x",
            }
        }
    )
    _check("error present", "error" in out, str(out))
    _check(
        "error mentions control_image",
        "control_image" in out.get("error", "").lower(),
        out.get("error", ""),
    )


def test_seed_determinism_documented():
    _section("seed determinism — same seed produces same recorded seed_used")
    _reset_caches()
    out1 = H.handler(
        {"input": {"prompt": "x", "seed": 314, "width": 64, "height": 64}}
    )
    out2 = H.handler(
        {"input": {"prompt": "x", "seed": 314, "width": 64, "height": 64}}
    )
    s1 = out1["results"][0]["seed_used"]
    s2 = out2["results"][0]["seed_used"]
    _check("seed_used == 314 (run 1)", s1 == 314, str(s1))
    _check("seed_used == 314 (run 2)", s2 == 314, str(s2))
    _check("seeds match", s1 == s2)


def test_random_seed_generated():
    _section("seed=None -> random seed is generated and surfaced")
    _reset_caches()
    out = H.handler({"input": {"prompt": "x", "width": 64, "height": 64}})
    r = out["results"][0]
    _check(
        "seed_used is an int",
        isinstance(r.get("seed_used"), int),
        str(type(r.get("seed_used"))),
    )
    _check("seed_used >= 0", r.get("seed_used") >= 0)


def test_pipeline_cache_reuse():
    _section("pipeline cache — same (model,mode,dtype) reused across requests")
    _reset_caches()
    H.handler({"input": {"prompt": "a", "width": 64, "height": 64, "seed": 1}})
    H.handler({"input": {"prompt": "b", "width": 64, "height": 64, "seed": 2}})
    loads = _FAKE_DIFFUSERS_CALLS["from_pretrained"]
    _check(
        "from_pretrained called exactly once",
        len(loads) == 1,
        str(loads),
    )


def test_lora_url():
    _section("end-to-end — LoRA load via HF repo id")
    _reset_caches()
    out = H.handler(
        {
            "input": {
                "prompt": "a pixel art knight",
                "lora_url": "alvdansen/frosting_lane_flux",
                "lora_scale": 0.85,
                "width": 64,
                "height": 64,
                "seed": 1,
            }
        }
    )
    _check("no error", "error" not in out, str(out)[:300])
    _check(
        "load_lora_weights called",
        len(_FAKE_DIFFUSERS_CALLS["load_lora_weights"]) == 1,
        str(_FAKE_DIFFUSERS_CALLS["load_lora_weights"]),
    )
    _check(
        "fuse_lora called with scale 0.85",
        0.85 in _FAKE_DIFFUSERS_CALLS["fuse_lora"],
        str(_FAKE_DIFFUSERS_CALLS["fuse_lora"]),
    )
    _check(
        "lora_url echoed",
        out.get("lora_url") == "alvdansen/frosting_lane_flux",
        str(out.get("lora_url")),
    )


def test_lora_not_loaded_when_absent():
    _section("LoRA — no load when lora_url is absent")
    _reset_caches()
    out = H.handler(
        {"input": {"prompt": "x", "width": 64, "height": 64, "seed": 1}}
    )
    _check("no error", "error" not in out, str(out)[:300])
    _check(
        "load_lora_weights NOT called",
        len(_FAKE_DIFFUSERS_CALLS["load_lora_weights"]) == 0,
        str(_FAKE_DIFFUSERS_CALLS["load_lora_weights"]),
    )


def test_output_format_jpg():
    _section("output_format jpg — header is JPEG")
    _reset_caches()
    out = H.handler(
        {
            "input": {
                "prompt": "x",
                "output_format": "jpg",
                "jpeg_quality": 80,
                "width": 64,
                "height": 64,
                "seed": 1,
            }
        }
    )
    _check(
        "output_format echoed",
        out.get("defaults", {}).get("output_format") == "jpg",
        str(out.get("defaults", {})),
    )
    r = out["results"][0]
    raw = base64.b64decode(r["images_b64"][0])
    _check(
        "decoded bytes start with JPEG SOI marker",
        raw[:2] == b"\xff\xd8",
        repr(raw[:4]),
    )


def test_output_format_webp():
    _section("output_format webp — header is WEBP RIFF")
    _reset_caches()
    out = H.handler(
        {
            "input": {
                "prompt": "x",
                "output_format": "webp",
                "width": 64,
                "height": 64,
                "seed": 1,
            }
        }
    )
    r = out["results"][0]
    raw = base64.b64decode(r["images_b64"][0])
    _check(
        "decoded bytes start with RIFF marker",
        raw[:4] == b"RIFF",
        repr(raw[:8]),
    )
    _check(
        "WEBP signature present",
        raw[8:12] == b"WEBP",
        repr(raw[8:16]),
    )


def test_per_prompt_error_capture():
    _section("per-prompt error capture in batch")
    _reset_caches()
    out_first = H.handler(
        {"input": {"prompt": "warmup", "seed": 1, "width": 64, "height": 64}}
    )
    _check("warmup ok", "error" not in out_first, str(out_first)[:200])

    bundle = list(H._PIPE_CACHE.values())[0]
    pipe = bundle["pipe"]
    pipe_cls = type(pipe)
    original_call = pipe_cls.__call__
    state = {"n": 0}

    def flaky(self, **kwargs):
        state["n"] += 1
        if state["n"] == 2:
            raise RuntimeError("simulated oom on prompt 2")
        return original_call(self, **kwargs)

    pipe_cls.__call__ = flaky

    try:
        out = H.handler(
            {
                "input": {
                    "prompts": ["alpha", "beta", "gamma"],
                    "width": 64,
                    "height": 64,
                    "seed": 11,
                }
            }
        )
    finally:
        pipe_cls.__call__ = original_call

    rs = out["results"]
    _check("three results", len(rs) == 3, str(len(rs)))
    _check(
        "prompt 0 ok",
        "images_b64" in rs[0] and "error" not in rs[0],
        str(rs[0])[:200],
    )
    _check(
        "prompt 1 captured error",
        "error" in rs[1] and "simulated oom" in rs[1]["error"],
        str(rs[1])[:200],
    )
    _check(
        "prompt 2 ok",
        "images_b64" in rs[2] and "error" not in rs[2],
        str(rs[2])[:200],
    )


def test_max_sequence_length_forwarded():
    _section("max_sequence_length is forwarded to pipeline")
    _reset_caches()
    out = H.handler(
        {
            "input": {
                "prompt": "a long, descriptive prompt about a place",
                "model": "black-forest-labs/FLUX.1-dev",
                "max_sequence_length": 384,
                "width": 64,
                "height": 64,
                "seed": 1,
            }
        }
    )
    _check("no error", "error" not in out, str(out)[:300])
    pipe_calls = _FAKE_DIFFUSERS_CALLS["pipe_call"]
    _check(
        "max_sequence_length forwarded",
        pipe_calls[0]["kwargs"].get("max_sequence_length") == 384,
        str(pipe_calls[0]),
    )


def test_dtype_label_in_response():
    _section("dtype echoed in top-level response")
    _reset_caches()
    out = H.handler(
        {"input": {"prompt": "x", "width": 64, "height": 64, "seed": 1}}
    )
    _check(
        "dtype label present",
        isinstance(out.get("dtype"), str) and out["dtype"],
        str(out.get("dtype")),
    )
    _check(
        "dtype label is float32 (CPU fake)",
        out.get("dtype") == "float32",
        str(out.get("dtype")),
    )




def main():
    started = time.time()
    suites = [
        test_constants_present,
        test_defaults_by_model,
        test_collect_prompts,
        test_handler_missing_input,
        test_handler_unknown_model,
        test_handler_allow_any_model,
        test_handler_unknown_task,
        test_handler_unknown_format,
        test_text_to_image_end_to_end,
        test_text_to_image_dev_defaults,
        test_batch_prompts,
        test_num_images_per_prompt,
        test_image_to_image,
        test_inpainting,
        test_inpainting_missing_mask,
        test_img2img_missing_init,
        test_controlnet_canny,
        test_controlnet_depth,
        test_controlnet_bad_control_type,
        test_controlnet_missing_image,
        test_seed_determinism_documented,
        test_random_seed_generated,
        test_pipeline_cache_reuse,
        test_lora_url,
        test_lora_not_loaded_when_absent,
        test_output_format_jpg,
        test_output_format_webp,
        test_per_prompt_error_capture,
        test_max_sequence_length_forwarded,
        test_dtype_label_in_response,
    ]
    for fn in suites:
        try:
            fn()
        except Exception:
            print(f"  FAIL {fn.__name__} raised:")
            traceback.print_exc()
            _FAILURES.append(fn.__name__)

    dur = time.time() - started
    print(f"\n--- Done in {dur:.1f}s — {len(_FAILURES)} failure(s) ---")
    if _FAILURES:
        for f in _FAILURES:
            print(f"  FAIL {f}")
        sys.exit(1)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
