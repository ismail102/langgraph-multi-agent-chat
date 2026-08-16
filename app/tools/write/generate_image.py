"""generate_image -- WRITE tool: creates a new image file on disk via
FLUX.1-dev (diffusers, GPU). A diffusion pipeline is orthogonal to vLLM
(not a chat-completions call), ported unchanged from the Ollama version.
Goes through the approval gate before it ever executes."""

import threading
import time
from pathlib import Path

from pydantic import BaseModel, Field

from app.config import (FLUX_CPU_OFFLOAD, FLUX_DEVICE, FLUX_GUIDANCE, FLUX_IMG2IMG_STRENGTH,
                        FLUX_MODEL, FLUX_SIZE, FLUX_STEPS, IMAGE_OUT_DIR)
from app.tools.registry import ToolContext, ToolSpec, registry

_flux_pipe = None
_flux_img2img_pipe = None
_flux_lock = threading.Lock()


class GenerateImageInput(BaseModel):
    prompt: str = Field(..., min_length=1, description="Vivid description of the image to generate.")
    reference_image_path: str | None = Field(
        default=None, description="Optional existing photo to use as the img2img starting point.")


class GenerateImageOutput(BaseModel):
    image_path: str
    url: str


def _get_flux_pipeline(log):
    """Load FLUX.1-dev once and cache it. Loading takes 1-2 minutes and
    ~24GB of VRAM, so this must never run per-request."""
    global _flux_pipe
    if _flux_pipe is not None:
        return _flux_pipe

    import torch
    from diffusers import FluxPipeline

    log(f"Loading {FLUX_MODEL} (first time takes 1-2 min)...")
    pipe = FluxPipeline.from_pretrained(FLUX_MODEL, torch_dtype=torch.bfloat16)

    gpu_index = int(FLUX_DEVICE.split(":")[1]) if ":" in FLUX_DEVICE else 0

    if FLUX_CPU_OFFLOAD:
        log(f"FLUX_CPU_OFFLOAD=1 -> CPU offload on GPU {gpu_index}")
        pipe.enable_model_cpu_offload(gpu_id=gpu_index)
    elif torch.cuda.is_available():
        if gpu_index >= torch.cuda.device_count():
            log(f"WARNING: {FLUX_DEVICE} not found (only {torch.cuda.device_count()} GPU(s)); using cuda:0")
            gpu_index = 0
        log(f"Moving model to cuda:{gpu_index}: {torch.cuda.get_device_name(gpu_index)}")
        pipe = pipe.to(f"cuda:{gpu_index}")
    else:
        log("WARNING: no CUDA GPU found, falling back to CPU (very slow)")

    _flux_pipe = pipe
    return _flux_pipe


def _get_flux_img2img_pipeline(log):
    global _flux_img2img_pipe
    if _flux_img2img_pipe is not None:
        return _flux_img2img_pipe

    from diffusers import FluxImg2ImgPipeline

    txt2img_pipe = _get_flux_pipeline(log)
    log("Building img2img pipeline from cached components...")
    _flux_img2img_pipe = FluxImg2ImgPipeline.from_pipe(txt2img_pipe)
    return _flux_img2img_pipe


def _run_flux(prompt: str, reference_image_path: str | None, log) -> Path:
    import torch
    from PIL import Image

    with _flux_lock:  # one generation at a time; parallel runs would OOM the GPU
        seed = int(time.time() * 1000) % (2**32)

        def on_step(pipeline, step, timestep, kwargs):
            if step % 10 == 0 or step == FLUX_STEPS - 1:
                log(f"Step {step + 1}/{FLUX_STEPS}")
            return kwargs

        if reference_image_path:
            pipe = _get_flux_img2img_pipeline(log)
            init_image = Image.open(reference_image_path).convert("RGB").resize((FLUX_SIZE, FLUX_SIZE))
            log(f"Generating {FLUX_SIZE}x{FLUX_SIZE} from reference photo, "
                f"strength {FLUX_IMG2IMG_STRENGTH}, seed {seed}...")
            image = pipe(
                prompt, image=init_image, strength=FLUX_IMG2IMG_STRENGTH,
                height=FLUX_SIZE, width=FLUX_SIZE, guidance_scale=FLUX_GUIDANCE,
                num_inference_steps=FLUX_STEPS, max_sequence_length=512,
                generator=torch.Generator("cpu").manual_seed(seed), callback_on_step_end=on_step,
            ).images[0]
        else:
            pipe = _get_flux_pipeline(log)
            log(f"Generating {FLUX_SIZE}x{FLUX_SIZE}, {FLUX_STEPS} steps, seed {seed}...")
            image = pipe(
                prompt, height=FLUX_SIZE, width=FLUX_SIZE, guidance_scale=FLUX_GUIDANCE,
                num_inference_steps=FLUX_STEPS, max_sequence_length=512,
                generator=torch.Generator("cpu").manual_seed(seed), callback_on_step_end=on_step,
            ).images[0]

    filename = f"generated_{int(time.time())}.png"
    out_path = IMAGE_OUT_DIR / filename
    image.save(out_path)
    return out_path


async def _handler(args: GenerateImageInput, ctx: ToolContext) -> GenerateImageOutput:
    import asyncio

    try:
        out_path = await asyncio.to_thread(_run_flux, args.prompt, args.reference_image_path, ctx.log)
    except ImportError as e:
        raise RuntimeError(
            f"Image libraries not installed ({e}). Run: pip install torch diffusers "
            "transformers accelerate sentencepiece protobuf"
        )
    except Exception as e:
        err = str(e)
        hint = ""
        if "gated" in err.lower() or "401" in err or "403" in err:
            hint = (" FLUX.1-dev is a gated model: accept the license at "
                    "https://huggingface.co/black-forest-labs/FLUX.1-dev and run "
                    "`huggingface-cli login` (or set HF_TOKEN).")
        elif "out of memory" in err.lower():
            hint = " GPU out of memory: restart with FLUX_CPU_OFFLOAD=1, or free up VRAM."
        raise RuntimeError(f"Image generation failed: {err[:300]}.{hint}")

    ctx.log(f"Saved to {out_path}")
    return GenerateImageOutput(image_path=str(out_path), url=f"/images/{out_path.name}")


registry.register(ToolSpec(
    name="generate_image",
    description="Generate a new image from a text prompt (optionally from a reference photo) via FLUX.1-dev.",
    input_model=GenerateImageInput,
    output_model=GenerateImageOutput,
    handler=_handler,
    is_write=True,
))
