# %%
# Plotting subversions of every agent
import start
from ai_benchmark.agents import (
    ApplicationAgent,
    FirstAgent,
    MCPAgentAtomic,
    SupervisorSubAgent,
    PlannerExecutorAgent,
)

mcp_agent = MCPAgentAtomic(
    name="MCPAgentAtomic",
    path_mcp="../../cast_mcp_tools.yaml",
)
mcp_agent.plot_graph()
# %%
planner_executor_agent = PlannerExecutorAgent(
    name="PlannerExecutorAgent",
    path_mcp="../../cast_mcp_tools.yaml",
)
planner_executor_agent.plot_graph()
# %%
application_agent = ApplicationAgent(name="ApplicationAgent")
application_agent.plot_graph()
# %%
first_agent = FirstAgent(name="FirstAgent")
first_agent.plot_graph()
# %%
supervisor_sub_agent = SupervisorSubAgent(name="SupervisorSubAgent")
supervisor_sub_agent.plot_graph()
# %%
