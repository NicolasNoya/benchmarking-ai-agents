from time import sleep
from typing import Any, Dict

from langsmith import Client

from ai_benchmark.metrics.base import BaseMetric


class ObservationalMetric(BaseMetric):
    """A metric that will output various statistics about the agent's response: the number of
    tokens used, the total cost, and the total time taken for the response.
    As well as some non-statistical values that might be useful, such as feedback and errors.
    This metric relies on the traceability features of LangSmith to access the details of the agent's execution for this reason will only work if the
    agent is a subclass of our BaseAgent.
    """

    def __init__(self, name: str = "TokensMetric", **kwargs) -> None:
        super().__init__(name)

    def compute(self, output: dict, **kwargs) -> Dict[str, Any]:
        """Compute the total number of tokens used in the agent's response, including
        both the final answer and any thought that the agent might have taken.
        Args: output (dict): The output of the agent, expected to contain a 'messages'
        key with the conversation history. Returns: Dict[str, Any]: A dictionary containing
        the total number of tokens used and the total cost.
        """
        langsmith_run_id = output.get("langsmith_id", None)
        if langsmith_run_id is None:
            raise ValueError(
                "Output dictionary must contain 'langsmith_id' key for traceability."
            )
        client = Client()
        sleep(10)
        run: Dict[str, Any] = client.read_run(langsmith_run_id).model_dump()
        start_time: Any | None = run.get("start_time", None)
        end_time: Any | None = run.get("end_time", None)
        total_time: float | str = (
            (end_time - start_time).total_seconds()
            if start_time and end_time
            else "UNK"
        )

        output_dict = {
            "total_tokens": run.get("total_tokens", "UNK"),
            "prompt_tokens": run.get("prompt_tokens", "UNK"),
            "completion_tokens": run.get("completion_tokens", "UNK"),
            "total_cost": run.get("total_cost", "UNK"),
            "total_time": total_time,
            "feedback_stats": run.get("feedback_stats", "UNK"),
            "id": langsmith_run_id,
            "error": run.get("error", None),
        }
        return output_dict
