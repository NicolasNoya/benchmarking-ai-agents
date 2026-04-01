import pandas as pd


class Benchmarking:
    """
    A class to manage the benchmarking process of AI agents.
    """

    def __init__(self):
        self.output_dict = {}
        self.benchmark_executed = False

    def __call__(self, agents, metrics, prompts):
        """
        Run the benchmark by evaluating the given agents on the provided prompts using the specified metrics.

        Args:
        agents: A list of agents to be evaluated.
        metrics: A list of metrics to evaluate the agent's performance.
        prompts: A list of prompts to test the agents on.

        Returns:
        None
        """
        self._create_benchmark(agents, metrics, prompts)

    def _create_benchmark(self, agents, metrics, prompts):
        """Create a benchmark by evaluating the given agents on the provided prompts using the specified metrics.

        Args:
        agents: A list of agents to be evaluated.
        metrics: A list of metrics to evaluate the agent's performance.
        prompts: A list of prompts to test the agents on.
        """
        output_dict = {}
        output_dict["counts"] = len(prompts)
        for agent in agents:
            output_dict[agent.name] = {}
        for prompt in prompts:
            for agent in agents:
                agent_response = agent(prompt)
                for metric in metrics:
                    metric_result = metric(agent_response, user_request=prompt)
                    for k, v in metric_result.items():
                        if v is not None and isinstance(v, (int, float)):
                            if k not in output_dict[agent.name]:
                                output_dict[agent.name][f"{k}"] = []
                            output_dict[agent.name][f"{k}"].append(v)

        self.output_dict = output_dict
        self.benchmark_executed = True

    def __str__(self):
        if not self.benchmark_executed:
            raise ValueError("Benchmarking has not been executed yet.")
        output_str = ""

        for agent_name, metrics_dict in self.output_dict.items():
            if agent_name == "counts":
                continue
            output_str += f"Agent: {agent_name}\n"
            for metric_name, values in metrics_dict.items():
                mean_value = sum(values) / len(values) if len(values) > 0 else 0
                std_value = (
                    (sum((x - mean_value) ** 2 for x in values) / len(values))
                    ** 0.5
                    if len(values) > 0
                    else 0
                )
                output_str += (
                    f"  {metric_name}: {mean_value:.4f} ± {std_value:.4f}\n"
                )
        return output_str

    def to_dataframe(self):
        if not self.benchmark_executed:
            raise ValueError("Benchmarking has not been executed yet.")

        data = []
        for agent_name, metrics_dict in self.output_dict.items():
            if agent_name == "counts":
                continue
            row = {"agent": agent_name}
            for metric_name, values in metrics_dict.items():
                mean_value = sum(values) / len(values) if len(values) > 0 else 0
                row[f"{metric_name}_mean"] = mean_value
                row[f"{metric_name}_std"] = (
                    (sum((x - mean_value) ** 2 for x in values) / len(values))
                    ** 0.5
                    if len(values) > 0
                    else 0
                )
            data.append(row)

        df = pd.DataFrame(data)
        return df
