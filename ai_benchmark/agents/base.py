import abc

from IPython.display import Image, display
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree


class BaseAgent:
    """
    A base class for all agents in the system.
    """

    def __init__(
        self, name: str, url: str, model: str, answer_in_markdown: bool = True
    ):
        """Initialize the agent with a name.

        Args:
            name: The name of the agent.
            url: The URL of the agent.
            model: The model of the agent.
            answer_in_markdown: Whether to answer in markdown format.
        """
        self.name = name
        self.url = url
        self.graph = None  # IMPORTANT: The agent graph should be defined in this attribute.
        self.model = model
        self.answer_in_markdown = answer_in_markdown

    @traceable
    def __call__(self, *args, **kwargs):
        if self.graph is None:
            raise ValueError(
                "Agent graph is not set. Use the attribute 'graph' to define the agent graph."
            )
        run_tree = get_current_run_tree()
        output_dict = self.invoke(*args, **kwargs)
        output_dict["langsmith_id"] = run_tree.id
        return output_dict

    @abc.abstractmethod
    def invoke(self, observation, **kwargs):
        """
        Define the action taken by the agent based on the observation.

        :param observation: The current observation from the environment.
        :return: The action to be taken by the agent.
        """

    @abc.abstractmethod
    def perceive(self, environment, **kwargs):
        """
        Update the agent's state based on the environment.

        :param environment: The current state of the environment.
        """

    def plot_graph(self):
        """
        Plot the agent's graph.
        """
        img = Image(self.graph.get_graph().draw_mermaid_png())
        display(img)
