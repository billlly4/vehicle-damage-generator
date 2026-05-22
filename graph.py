"""
LangGraph StateGraph for the car-damage image generation pipeline.

Flow:  START → planner → prompt_enricher → generator → validator → csv_writer → END

The generator node is async, so use graph.ainvoke() to run the pipeline.
"""

from typing import List, Optional, TypedDict

from langgraph.graph import StateGraph, START, END

from nodes import (
    make_plan_node,
    make_prompt_node,
    make_generator_node,
    make_validator_node,
    make_csv_node,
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
    status:          str
    error:           Optional[str]


def build_graph(output_dir: str = OUTPUT_DIR):
    """Build and compile the pipeline graph. Use graph.ainvoke() to run."""
    graph = StateGraph(PipelineState)

    graph.add_node("planner",          make_plan_node(output_dir))
    graph.add_node("prompt_enricher",  make_prompt_node())
    graph.add_node("generator",        make_generator_node())
    graph.add_node("validator",        make_validator_node())
    graph.add_node("csv_writer",       make_csv_node())

    graph.add_edge(START,              "planner")
    graph.add_edge("planner",          "prompt_enricher")
    graph.add_edge("prompt_enricher",  "generator")
    graph.add_edge("generator",        "validator")
    graph.add_edge("validator",        "csv_writer")
    graph.add_edge("csv_writer",       END)

    return graph.compile()
