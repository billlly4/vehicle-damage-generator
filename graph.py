"""
LangGraph StateGraph for the car-damage image generation pipeline.

Flow:
  START → planner → prompt_enricher → generator → validator ─┐
                                           ↑                  │ failures + retries left?
                                      retry_planner ←─────────┘
                                                    no failures / max retries
                                                              ↓
                                                         csv_writer → END
"""

from typing import List, Optional, TypedDict

from langgraph.graph import StateGraph, START, END

from nodes import (
    make_plan_node,
    make_prompt_node,
    make_generator_node,
    make_validator_node,
    make_csv_node,
    make_retry_node,
    MAX_RETRIES,
)
from config import OUTPUT_DIR


class PipelineState(TypedDict):
    tasks:           List[dict]
    output_dir:      str
    total:           int
    progress:        int
    enriched_tasks:  List[dict]
    generated:       List[dict]
    failed:          List[dict]
    valid_images:    List[dict]
    csv_path:        str
    total_generated: int
    retry_count:     int
    status:          str
    error:           Optional[str]


def _should_retry(state: PipelineState) -> str:
    has_failures  = len(state.get("failed", [])) > 0
    retries_left  = state.get("retry_count", 0) < MAX_RETRIES
    if has_failures and retries_left:
        return "retry_planner"
    return "csv_writer"


def build_graph(output_dir: str = OUTPUT_DIR):
    """Build and compile the pipeline graph. Use graph.ainvoke() to run."""
    graph = StateGraph(PipelineState)

    graph.add_node("planner",         make_plan_node(output_dir))
    graph.add_node("prompt_enricher", make_prompt_node())
    graph.add_node("generator",       make_generator_node())
    graph.add_node("validator",       make_validator_node())
    graph.add_node("retry_planner",   make_retry_node())
    graph.add_node("csv_writer",      make_csv_node())

    graph.add_edge(START,             "planner")
    graph.add_edge("planner",         "prompt_enricher")
    graph.add_edge("prompt_enricher", "generator")
    graph.add_edge("generator",       "validator")
    graph.add_conditional_edges("validator", _should_retry, {
        "retry_planner": "retry_planner",
        "csv_writer":    "csv_writer",
    })
    graph.add_edge("retry_planner",   "generator")
    graph.add_edge("csv_writer",      END)

    return graph.compile()
