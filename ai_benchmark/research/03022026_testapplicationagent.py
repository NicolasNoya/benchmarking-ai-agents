# %%
import start

from ai_benchmark.agents.applicationagent import ApplicationAgent

agent = ApplicationAgent()
agent.plot_graph()
# the correct name is HR Management
output = agent("give me the list of all the applications")
# %%
for tool in agent.model_tools.kwargs["tools"]:
    print(tool["function"]["name"])
# print(output["messages"][-1].content)
# %%
output
# %%
for msg in output["messages"]:
    print(type(msg))
    print(msg.content)

# %%
output.response_metadata
# %%
from langsmith import Client

client = Client()

run = client.read_run("019c5233-d0cd-74f2-9ba5-9307640081eb")

# %%
print(run.total_tokens)
print(run.prompt_tokens)
print(run.completion_tokens)
print(run.name)
print(run.prompt_token_details)
# %%
for k in run.model_dump().keys():
    print(f"{k}: {run.model_dump()[k]}")

# %%
start_time = run.model_dump().get("start_time", None)
end_time = run.model_dump().get("end_time", None)
total_time = end_time - start_time
print("Total time:", total_time)
