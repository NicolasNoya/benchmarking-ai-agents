from typing import List

from ai_benchmark.benchmarking import Benchmarking
from ai_benchmark.metrics import BaseMetric


class Task:
    """The idea behind this class is to encapsulate the concept of different software engineering tasks, such as code review, documentation, etc.
    Each task will have its own set of prompts and metrics to evaluate the performance of AI agents on that specific task.
    The idea for a full benchmark would be to have a set of tasks for each software engineering activity.
    This way we can create a task for code review, a task for documentation, a task for testing, etc.
    """

    def __init__(
        self, name, description, prompts: List[str], metrics: List[BaseMetric]
    ):
        self.name = name
        self.description = description
        self.prompts = prompts
        self.metrics = metrics
        self.benchmarking = Benchmarking()

    def __str__(self):
        return f"Task(name={self.name}, description={self.description}"

    def __call__(self):
        """Run the task by executing the benchmark with the provided prompts and metrics.

        Returns:
            A DataFrame containing the results of the benchmark.
        """
        return self.execute()

    def execute(self):
        self.benchmarking(self.prompts, self.metrics)
        return self.benchmarking.to_dataframe()
