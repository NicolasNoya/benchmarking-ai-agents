# %%
import start
from dotenv import load_dotenv

from ai_benchmark.agents.a2aclient import A2AAgent
from ai_benchmark.agents.applicationagent import ApplicationAgent
from ai_benchmark.metrics import (
    LLMJudgeMetric,
    ObservationalMetric,
    QAFactualityMetric,
)

load_dotenv()
# %%
# a2aagent = A2AAgent()
fst
appagent = ApplicationAgent(name="appagent")
observational_metric = ObservationalMetric()
llmjudge_metric = LLMJudgeMetric(model="nvidia/nemotron-3-nano-30b-a3b:free")
qa_factuality_metric = QAFactualityMetric()
# plot the agent
appagent.plot_graph()
# %%
prompts = [
    "give me the list of all the applications",
    "Give me an overview of application HR Manager ",
    "Show me the architecture of application HR Manager",
    "List all applications available for discovery",
]

agents = [appagent]
metrics = [observational_metric, llmjudge_metric, qa_factuality_metric]

# %%

mean_output_dict = {
    "mean_tokens": 0,
    "mean_prompt_tokens": 0,
    "mean_completion_tokens": 0,
    "mean_cost": 0,
    "mean_time": 0,
    "counts": 0,
    "mean_faithfulness": 0,
    "mean_completeness": 0,
}

for prompt in prompts:
    print(f"Prompt: {prompt}")
    app_response = appagent(prompt)
    app_observational_metrics = observational_metric.compute(app_response)
    app_llmjudge_result = llmjudge_metric.compute(
        app_response, user_request=prompt
    )
    mean_output_dict["mean_tokens"] += app_observational_metrics.get(
        "total_tokens", 0
    )
    print(
        f"Observational Metrics: {app_observational_metrics.get('total_tokens', 0)}"
    )
    mean_output_dict["mean_prompt_tokens"] += app_observational_metrics.get(
        "prompt_tokens", 0
    )
    mean_output_dict["mean_completion_tokens"] += app_observational_metrics.get(
        "completion_tokens", 0
    )
    if isinstance(app_observational_metrics.get("total_time", 0), (int, float)):
        mean_output_dict["mean_cost"] += app_observational_metrics.get(
            "total_cost", 0
        )
    mean_output_dict["mean_time"] += (
        app_observational_metrics.get("total_time", 0)
        if isinstance(
            app_observational_metrics.get("total_time", 0), (int, float)
        )
        else 0
    )
    mean_output_dict["mean_faithfulness"] += app_llmjudge_result.get(
        "faithfulness", 0
    )
    mean_output_dict["mean_completeness"] += app_llmjudge_result.get(
        "completeness", 0
    )
    mean_output_dict["counts"] += 1
# %%
print(
    f"""
Mean Output Metrics:
- Mean Tokens: {mean_output_dict['mean_tokens']/mean_output_dict['counts'] if mean_output_dict['counts'] > 0 else 1}
- Mean Prompt Tokens: {mean_output_dict['mean_prompt_tokens']/mean_output_dict['counts'] if mean_output_dict['counts'] > 0 else 1}
- Mean Completion Tokens: {mean_output_dict['mean_completion_tokens']/mean_output_dict['counts'] if mean_output_dict['counts'] > 0 else 1}
- Mean Cost: {mean_output_dict['mean_cost']/mean_output_dict['counts'] if mean_output_dict['counts'] > 0 else 1}
- Mean Time: {mean_output_dict['mean_time']/mean_output_dict['counts'] if mean_output_dict['counts'] > 0 else 1}
- Mean Faithfulness: {mean_output_dict['mean_faithfulness']/mean_output_dict['counts'] if mean_output_dict['counts'] > 0 else 1}
- Mean Completeness: {mean_output_dict['mean_completeness']/mean_output_dict['counts'] if mean_output_dict['counts'] > 0 else 1}
"""
)
# %%
output_dict = {}
output_dict["counts"] = 0
for prompt in prompts:
    for agent in agents:
        agent_response = agent(prompt)
        output_dict[agent.name] = {}
        for metric in metrics:
            metric_result = metric(agent_response, user_request=prompt)
            for k, v in metric_result.items():
                if v is not None and isinstance(v, (int, float)):
                    output_dict[agent.name][f"mean_{k}"] = (
                        output_dict[agent.name].get(f"mean_{k}", 0) + v
                    )
    output_dict["counts"] += 1

print(output_dict)
# %%
for agent_name, metrics_dict in output_dict.items():
    if agent_name == "counts":
        continue
    print(f"Agent: {agent_name}")
    for metric_name, total_value in metrics_dict.items():
        mean_value = (
            total_value / output_dict["counts"]
            if output_dict["counts"] > 0
            else 1
        )
        print(f"  {metric_name}: {mean_value}")
# %%
application_agent = ApplicationAgent(
    name="ApplicationAgent",
    url="nvidia/nemotron-3-nano-30b-a3b:free",
    base_url="https://openrouter.ai/api/v1",
    temperature=0.0,  # Deterministic for consistent benchmarking
)
