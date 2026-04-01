"""
How to define a metric:
1. Create a new class that inherits from `BaseMetric`.
2. Implement the `compute` method to calculate the metric based on the agent's output and any
additional context or reference outputs.
3. Optionally, implement the `reset` method if your metric
    maintains internal state that needs to be cleared between evaluations or it requires to
    reset the agent's state
4. To call the metric on the agent's output simply use:
    metric = YourMetric()
    print(metric)
    score = metric(agent_output, ...)

NOTE: A docstring of the metrics is compulsory.

"""

import abc
from typing import Any


class BaseMetric:
    """
    Abstract base class for a metric.
    """

    def __init__(self, name: str, **kwargs):
        self.name = name
        if self.__doc__ is None:
            raise ValueError(
                "Metric class must have a description of the metric."
            )
        else:
            self.desc = self.__doc__

    @abc.abstractmethod
    def compute(self, output: dict, **kwargs) -> Any:
        """
        Compute the metric for a given agent output.

        Args:
            output: The output of the agent (can be text, action list, graph, etc.)
            kwargs: Optional extra information (context, reference output, environment state)

        Returns:
            A numeric score representing the metric
        """

    def __call__(self, output: dict, **kwargs) -> Any:
        """
        Allow the metric to be called directly.

        Args:
            output: The output of the agent (can be text, action list, graph, etc.)
            kwargs: Optional extra information (context, reference output, environment state)

        Returns:
            A numeric score representing the metric
        """
        return self.compute(output, **kwargs)

    def reset(self):
        """Optional method to reset internal states of the metric and of the agent"""
        pass

    def __str__(self):
        return f"{self.name}: {self.desc}"
