from config import KNOWLEDGE_DIR
from prompts import PromptBuilder


def make_prompt_node():
    """
    Returns a LangGraph node that enriches each planned task with a
    prompt built from the knowledge-base text files.
    The PromptBuilder is constructed once and reused for all tasks.
    """
    builder = PromptBuilder(KNOWLEDGE_DIR)

    def node(state: dict) -> dict:
        tasks    = state["tasks"]
        enriched = []
        for task in tasks:
            positive, negative = builder.build(
                damage_types=task["damage_types"],
                seed=task["seed"],
            )
            enriched.append({**task, "prompt": positive, "negative_prompt": negative})

        return {"enriched_tasks": enriched, "status": "prompts_ready"}

    return node
