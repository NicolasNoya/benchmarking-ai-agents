# %%
import os
from typing import Annotated, TypedDict
import json

from dotenv import load_dotenv
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage,
)
from langgraph.graph import END, START, StateGraph

from ai_benchmark.agents.base import BaseAgent
from ai_benchmark.tools import (
    get_mcp_tools,
    list_applications_tool,
)
from ai_benchmark.utils import (
    ChatWrapper,
    get_prompt_template,
    run_tool_with_timeout,
    extract_json,
)
from operator import add

load_dotenv()


class AgentState(TypedDict):
    query: str
    plan: list
    tool_results: Annotated[list, add]
    messages: str


class PlannerExecutorAgent(BaseAgent):
    """ """

    def __init__(
        self,
        name: str,
        model: str = os.environ.get("ANTHROPIC_MODEL"),
        base_url: str = os.environ.get("ANTHROPIC_BASE_URL"),
        temperature: float = 0.0,
        path_mcp: str = "../../cast_mcp_tools.yaml",
        name_planner_system_prompt: str = "peaplanner",
        name_tool_agent_system_prompt: str = "peatoolagent",
        name_final_agent_system_prompt: str = "peafinal",
        answer_in_markdown: bool = True,
    ):
        super().__init__(
            name,
            url=base_url,
            model=model,
            answer_in_markdown=answer_in_markdown,
        )

        self.tool_model = ChatWrapper(
            model=model,
            base_url=base_url,
            temperature=temperature,
            api_key=os.environ.get("LLM_API_KEY"),
            max_tokens=500,
        )
        self.planner_model = ChatWrapper(
            model=model,
            base_url=base_url,
            temperature=temperature,
            api_key=os.environ.get("LLM_API_KEY"),
            max_tokens=500,
        )
        self.final_model = ChatWrapper(
            model=model,
            base_url=base_url,
            temperature=temperature,
            api_key=os.environ.get("LLM_API_KEY"),
            max_tokens=500,
        )
        app_list = list_applications_tool.run({})

        # Define the system prompts
        self.planner_system_prompt = (
            get_prompt_template(name_planner_system_prompt)
            + "\n"
            + f"AVAILABLE APPLICATIONS:\n{app_list}"
        )
        self.tool_agent_system_prompt = get_prompt_template(
            name_tool_agent_system_prompt
        )
        self.final_agent_system_prompt = get_prompt_template(
            name_final_agent_system_prompt
        )

        self.graph = StateGraph(AgentState)
        self.tools = get_mcp_tools(path_mcp)

        # Add nodes
        self.graph.add_node(
            "planner",
            self._call_planner,
        )
        self.graph.add_node(
            "final",
            self._call_final,
        )
        for tool in self.tools:
            self.graph.add_node(f"{tool.name}_node", self._call_llm_tool(tool))
            self.graph.add_edge("planner", f"{tool.name}_node")
            self.graph.add_edge(
                f"{tool.name}_node", "final"
            )  # A node runs only after all upstream nodes have finished.

        # Add edges
        self.graph.add_edge(START, "planner")
        self.graph.add_edge("final", END)

        self.graph = self.graph.compile()

    def _call_planner(self, state: AgentState) -> AgentState:
        messages = [
            SystemMessage(content=self.planner_system_prompt),
            HumanMessage(content=state["query"]),
        ]
        response = self.planner_model.invoke(messages)
        return {"plan": response.content}

    def _call_llm_tool(self, tool):
        def node_function(state: AgentState):
            """This function will call the LLM with the plan and the tool
            description, the LLM will decide if it wants to call his tool or
            not, if it wants to call the tool it will return the a json with
            two keys:
            - call_tool: boolean, whether to call the tool or not
            - tool_args: arguments to call the tool with
            """
            sys_prpt = SystemMessage(
                content=f"""
                {self.tool_agent_system_prompt}

                TOOL NAME:
                {tool.name}

                TOOL DESCRIPTION:
                {tool.description}
                """
            )
            messages = [
                sys_prpt,
                HumanMessage(content=f"PLAN:\n{state['plan']}"),
            ]
            llm_dict = self.tool_model.invoke(messages)
            llm_dict = extract_json(llm_dict.content)

            if llm_dict["call_tool"]:
                tool_args = llm_dict.get("tool_args") or {}
                if (
                    tool_args.get("interaction_types") is None
                ):  # pydantic doesn't allow None values
                    tool_args["interaction_types"] = ""
                tool_result = run_tool_with_timeout(tool, tool_args, timeout=25)
                return {"tool_results": [str(tool_result)]}
            return {}

        return node_function

    def _call_final(self, state: AgentState) -> AgentState:
        messages = [
            SystemMessage(content=self.final_agent_system_prompt),
            HumanMessage(content=state["query"]),
            HumanMessage(content=state["tool_results"]),
        ]
        if self.answer_in_markdown:
            messages.append(
                HumanMessage(
                    content="Answer in markdown format, use bullet points if possible."
                )
            )
        response = self.final_model.invoke(messages)
        return {
            "messages": [
                ToolMessage(
                    content=str(state["tool_results"]),
                    tool_call_id="dummy_tool",
                ),
                response,
            ]
        }

    def invoke(self, prompt):
        return self.graph.invoke({"query": prompt})
