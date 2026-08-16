"""code agent: generates Python with the reasoning profile, then executes
it via the execute_code WRITE tool. Only reachable after this turn's
approval_gate has confirmed the write action once (see
orchestrator/graph.py) -- the retry-fix loop below calls the tool
repeatedly under that single approval, it never re-prompts per attempt."""

from app.config import MAX_FIX_ATTEMPTS
from app.model.parsing import extract_code
from app.model.router import default_router
from app.tools import registry

CODE_SYSTEM = """You are an expert Python developer. Write a complete, self-contained
Python script that solves the user's request. The script must:
- define the core logic as a function
- include a demo call in `if __name__ == "__main__":` that prints the result
- use only the Python standard library
Respond with ONLY a Python code block, no explanation."""


async def run_code_agent(query: str, turn_id: str, log) -> dict:
    log("code", "Generating code...")
    gen = await default_router.call_system_user(
        "reasoning", CODE_SYSTEM, query, turn_id=turn_id, node="reason_select_tool")
    code = extract_code(gen.content)
    log("code", f"Generated {len(code.splitlines())} lines. Executing...")

    for attempt in range(1, MAX_FIX_ATTEMPTS + 2):
        output, ok, _ = await registry.call(
            "execute_code", {"code": code}, turn_id=turn_id, log=lambda m: log("code", m), approved=True)
        if ok and output.success:
            log("code", f"Execution OK. Output: {output.stdout[:200]}")
            return {"code": code, "output": output.stdout, "success": True}

        error_text = output.stderr if ok else output.message
        log("code", f"Attempt {attempt} failed: {error_text[:200]}")
        if attempt > MAX_FIX_ATTEMPTS:
            return {"code": code, "output": error_text, "success": False}

        log("code", "Asking model to fix the error...")
        fix_prompt = (f"This code failed:\n```python\n{code}\n```\n"
                      f"Error:\n{error_text}\n\nReturn the FULL corrected script.")
        gen = await default_router.call_system_user(
            "reasoning", CODE_SYSTEM, fix_prompt, turn_id=turn_id, node="reason_select_tool")
        code = extract_code(gen.content)
