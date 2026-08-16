"""
Agent-level logic sits above the model layer and the tool registry: each
agent here composes ModelRouter calls (and, where relevant, tool calls)
into one step of the orchestrator's node graph.

    planner    -> classify_intent node (routes to one of the paths below)
    checker    -> part of the respond node (verifies the final answer)
    language   -> respond node for the default/no-tool-needed path
    code       -> reason_select_tool + execute_tool for code requests
    tester     -> validates code the `code` agent produced
    image_gen  -> reason_select_tool + execute_tool for image generation
    rag        -> the full 10-step document Q&A pipeline
    web_search -> the web_search tool + cited-answer synthesis; also feeds
                  live results into language/rag via needs_web_search

(analyze_image/save_note/search_notes/get_current_time are plain tools in
app/tools/ -- no separate agent wrapper needed, the orchestrator calls the
registry directly for those.)
"""

from app.agents.checker import check_answer
from app.agents.code import run_code_agent
from app.agents.image_gen import run_image_gen_agent
from app.agents.language import language_answer
from app.agents.planner import classify_intent
from app.agents.rag import run_rag_agent
from app.agents.tester import run_tester_agent
from app.agents.web_search import fetch_web_results, run_web_search_agent

__all__ = [
    "classify_intent",
    "check_answer",
    "language_answer",
    "run_code_agent",
    "run_tester_agent",
    "run_image_gen_agent",
    "run_rag_agent",
    "run_web_search_agent",
    "fetch_web_results",
]
