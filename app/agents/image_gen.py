"""image_gen agent: enhances the user's request into an image-generation
prompt (fast profile), then calls the generate_image WRITE tool. Only
reachable after this turn's approval_gate has confirmed the write action
(see orchestrator/graph.py)."""

from app.model.router import default_router
from app.tools import registry


async def run_image_gen_agent(query: str, turn_id: str, log, reference_image_path: str | None = None) -> dict:
    log("image_gen", "Enhancing prompt with LLM...")
    if reference_image_path:
        instruction = (
            "Rewrite the user's request as a vivid image-generation prompt describing "
            "ONLY the new scene, action, outfit, and setting to apply to the person in "
            "the reference photo (a photo of them will be used as the starting image). "
            "Do not describe their face or identity. One sentence, no preamble."
        )
    else:
        instruction = (
            "Rewrite the user's request as a vivid, detailed image-generation prompt. "
            "One sentence describing subject, style, and lighting. No preamble."
        )
    gen = await default_router.call_system_user(
        "fast", instruction, query, turn_id=turn_id, node="reason_select_tool", temperature=0.7)
    prompt = gen.content
    log("image_gen", f"Prompt: {prompt}")

    output, ok, _ = await registry.call(
        "generate_image", {"prompt": prompt, "reference_image_path": reference_image_path},
        turn_id=turn_id, log=lambda m: log("image_gen", m), approved=True,
    )
    if not ok:
        return {"answer": f"Image generation failed: {output.message}", "path": None}
    return {"answer": f"Image generated (prompt: {prompt})\n\n![image]({output.url})", "path": output.image_path}
