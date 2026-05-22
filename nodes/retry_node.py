MAX_RETRIES = 3


def make_retry_node():
    def node(state: dict) -> dict:
        failed_tasks = state.get("failed", [])
        retry_count  = state.get("retry_count", 0)

        print(f"\nRetry {retry_count + 1}/{MAX_RETRIES}: resubmitting {len(failed_tasks)} failed tasks...")

        # Strip the error field before resubmitting
        retry_tasks = [{k: v for k, v in task.items() if k != "error"} for task in failed_tasks]

        return {
            "enriched_tasks": retry_tasks,
            "generated":      [],
            "failed":         [],
            "retry_count":    retry_count + 1,
        }

    return node
