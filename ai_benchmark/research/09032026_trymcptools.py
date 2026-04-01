# %%
import os

import start

from ai_benchmark.tools import get_mcp_tools
from ai_benchmark.utils.chatwrapper import ChatWrapper

tools = get_mcp_tools("../../cast_mcp_tools.yaml")
api_key = os.getenv("LLM_API_KEY")
base_url = os.getenv("ANTHROPIC_BASE_URL")
model_type = os.getenv("ANTHROPIC_MODEL")
print(base_url, model_type)

llm = ChatWrapper(
    model=model_type,
    base_url=base_url,
    api_key=api_key,
    temperature=0.0,
)

# %%
llm.bind_tools(tools)
# %%
response = llm.invoke("Show me the architecture of application HR Manager")
print(response)

# %%
import os

import start

from ai_benchmark.agents import MCPAgentAtomic

agent = MCPAgentAtomic("MCP Agent Atomic")
agent.plot_graph()
# %%
response = agent("Give me an overview of application HR Manager")
# %%
response

# %%
#
architectural_graph = agent.tools[6]
response = architectural_graph.invoke(
    {
        "application": "HR Manager",
    }
)
print(response)
