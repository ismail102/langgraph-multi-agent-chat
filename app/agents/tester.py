"""tester agent: writes a QA test script for previously-generated code and
runs it via the same approved execute_code tool call (see app/agents/code.py
for the approval-reuse rationale)."""

from app.model.parsing import extract_code
from app.model.router import default_router
from app.tools import registry

TESTER_SYSTEM = """You are a QA engineer. You receive a working Python script.
Write a NEW standalone test script that:
- includes the original function definition(s) copied verbatim
- calls the function with 3 different sample inputs (include an edge case)
- prints each input, the actual output, and PASS or FAIL vs your expected value
- ends by printing "ALL_TESTS_PASSED" only if every test passed
Respond with ONLY a Python code block."""


async def run_tester_agent(query: str, code: str, turn_id: str, log) -> dict:
    log("tester", "Writing test cases with sample inputs...")
    user = f"Original request: {query}\n\nWorking code:\n```python\n{code}\n```"
    gen = await default_router.call_system_user(
        "reasoning", TESTER_SYSTEM, user, turn_id=turn_id, node="reason_select_tool")
    test_code = extract_code(gen.content)

    log("tester", "Running validation tests...")
    output, ok, _ = await registry.call(
        "execute_code", {"code": test_code}, turn_id=turn_id, log=lambda m: log("tester", m), approved=True)
    passed = ok and output.success and "ALL_TESTS_PASSED" in output.stdout
    log("tester", "Tests PASSED ✓" if passed else "Tests FAILED ✗")
    return {"test_output": output.stdout if ok else output.message, "passed": passed}
