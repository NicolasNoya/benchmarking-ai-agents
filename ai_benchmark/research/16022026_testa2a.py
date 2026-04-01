# %%
import start

from ai_benchmark.agents.a2aclient import A2AAgent

agent = A2AAgent(name="a2a-agent", url="http://localhost:10000")
response = agent("List all applications you have access to")
print(response)
