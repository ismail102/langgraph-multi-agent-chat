"""analyze_image -- read-only, describes/answers questions about an
EXISTING image file already on disk (uploaded or referenced by path).
Requires a vision-capable model served by vLLM (see config.VISION_CAPABLE);
the default text-only Qwen2.5-7B-Instruct will report that cleanly instead
of erroring."""

import base64
import mimetypes
from pathlib import Path

from pydantic import BaseModel, Field

from app.config import VISION_CAPABLE
from app.model.router import default_router
from app.tools.registry import ToolContext, ToolSpec, registry

VISION_SYSTEM_PROMPT = (
    "You are a vision specialist. Analyze the provided image and answer the "
    "user's request about it accurately and specifically. If the user just "
    "asks what it is, give a concise caption."
)


class AnalyzeImageInput(BaseModel):
    image_path: str = Field(..., description="Path to an existing image file on disk.")
    question: str = Field(default="Describe this image.")


class AnalyzeImageOutput(BaseModel):
    answer: str


def _to_data_uri(image_path: str) -> str:
    mime, _ = mimetypes.guess_type(image_path)
    data = Path(image_path).read_bytes()
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime or 'image/png'};base64,{encoded}"


async def _handler(args: AnalyzeImageInput, ctx: ToolContext) -> AnalyzeImageOutput:
    if not Path(args.image_path).is_file():
        raise ValueError(f"No such image file: {args.image_path}")
    if not VISION_CAPABLE:
        return AnalyzeImageOutput(
            answer="This server is running a text-only model, so it can't analyze images. "
                   "Set LLM_MODEL to a vision-language model (e.g. Qwen/Qwen2.5-VL-7B-Instruct) "
                   "and VISION_CAPABLE=1 to enable this tool -- see README."
        )
    ctx.log(f"Analyzing {Path(args.image_path).name}...")
    data_uri = _to_data_uri(args.image_path)
    result = await default_router.call_system_user(
        "reasoning", VISION_SYSTEM_PROMPT, args.question,
        images=[data_uri], turn_id=ctx.turn_id, node="execute_tool",
    )
    ctx.log("Analysis complete")
    return AnalyzeImageOutput(answer=result.content)


registry.register(ToolSpec(
    name="analyze_image",
    description="Analyze an existing image file already on disk and answer a question about it.",
    input_model=AnalyzeImageInput,
    output_model=AnalyzeImageOutput,
    handler=_handler,
    is_write=False,
))
