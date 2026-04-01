# %%
import start
from dotenv import load_dotenv

from ai_benchmark.agents import PlannerExecutorAgent
from ai_benchmark.agents import SupervisorSubAgent
from ai_benchmark.tools import (
    get_mcp_tools,
)

# %%
agentSSA = SupervisorSubAgent("SupervisorSubAgent")
agentSSA("Give me an overview of application HR Manager")
# %%

agentPE = PlannerExecutorAgent("PlannerExecutorAgent")
agentPE("Give me an overview of application E-commerce")
# %%

tools = get_mcp_tools()
tool = tools[0]
tool.run({"page": 1, "interaction_types": ""})
