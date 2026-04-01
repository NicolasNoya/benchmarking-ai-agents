# %%
from ai_benchmark.agents.firstagent import FirstAgent

agent = FirstAgent()
output = agent("Give me the CVEs for the HR_Management_App application.")
print(output["messages"][-1].content)
agent.plot_graph()
