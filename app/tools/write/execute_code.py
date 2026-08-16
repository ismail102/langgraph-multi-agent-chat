"""execute_code -- WRITE tool: runs a Python script in a subprocess and
returns its stdout/stderr. A side-effecting action (arbitrary code
execution) just like generate_image, so it goes through the same approval
gate. app/agents/code.py may call this tool more than once within a
single approved turn (the generate-run-fix retry loop), but never without
that turn having passed the gate once -- see orchestrator/graph.py."""

import asyncio
import subprocess
import sys
import tempfile
from pathlib import Path

from pydantic import BaseModel, Field

from app.config import EXEC_TIMEOUT
from app.tools.registry import ToolContext, ToolSpec, registry


class ExecuteCodeInput(BaseModel):
    code: str = Field(..., min_length=1, description="Self-contained Python source to execute.")
    timeout_s: int = Field(default=EXEC_TIMEOUT, ge=1, le=120)


class ExecuteCodeOutput(BaseModel):
    success: bool
    stdout: str
    stderr: str


def _run_python(code: str, timeout: int) -> tuple[bool, str, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
        path = f.name
    try:
        result = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=timeout)
        return result.returncode == 0, result.stdout.strip(), result.stderr.strip()
    except subprocess.TimeoutExpired:
        return False, "", f"Timed out after {timeout}s"
    finally:
        Path(path).unlink(missing_ok=True)


async def _handler(args: ExecuteCodeInput, ctx: ToolContext) -> ExecuteCodeOutput:
    ctx.log(f"Executing {len(args.code.splitlines())}-line script (timeout {args.timeout_s}s)...")
    ok, stdout, stderr = await asyncio.to_thread(_run_python, args.code, args.timeout_s)
    ctx.log("Execution OK" if ok else f"Execution failed: {stderr[:200]}")
    return ExecuteCodeOutput(success=ok, stdout=stdout, stderr=stderr)


registry.register(ToolSpec(
    name="execute_code",
    description="Execute a self-contained Python script in a sandboxed subprocess and return its output.",
    input_model=ExecuteCodeInput,
    output_model=ExecuteCodeOutput,
    handler=_handler,
    is_write=True,
))
