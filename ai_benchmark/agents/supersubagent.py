import os
from typing import Annotated, TypedDict

from ai_benchmark.utils.utils import run_tool_with_timeout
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
    extract_json,
    get_prompt_template,
)
from operator import add

load_dotenv()


class SuperSubAgentState(TypedDict):
    query: str
    counter: int
    plan: str
    tool_results: Annotated[list, add]
    messages: str
    end_execution: bool


class SupervisorSubAgent(BaseAgent):
    """This agent will have a supervisor that will be constantly
      queried and a set of agents with a subset of tools each one.
      The first step will be for the supervisor to create a plan of
      which tools to use, then the subagents will execute the plan
      and return the results to the supervisor, then the supervisor
      will decide if the results are good or not and if it need another round of tool execution or will go to the final output.
      The graph will be as follows:

      Input
        ↓
    ┌─Supervisor <────────────────────────────────────┐
    |   ↓ (top counter times)                         │
    | Subagents (with access to a subset of tools)────┘
    |
    └> Final Output
    """

    def __init__(
        self,
        name: str,
        model: str = os.environ.get("ANTHROPIC_MODEL"),
        base_url: str = os.environ.get("ANTHROPIC_BASE_URL"),
        temperature: float = 0.0,
        path_mcp: str = "../../cast_mcp_tools.yaml",
        name_supervisor_system_prompt: str = "ssasupervisor",
        name_tool_agent_system_prompt: str = "ssatoolagent",
        name_final_agent_system_prompt: str = "ssafinal",
        answer_in_markdown: bool = True,
    ):
        super().__init__(
            name,
            url=base_url,
            model=model,
            answer_in_markdown=answer_in_markdown,
        )
        self.answer_in_markdown = answer_in_markdown

        self.tool_model = ChatWrapper(
            model=model,
            base_url=base_url,
            temperature=temperature,
            api_key=os.environ.get("LLM_API_KEY"),
            max_tokens=500,
        )
        self.supervisor_model = ChatWrapper(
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

        self.supervisor_system_prompt = (
            get_prompt_template(name_supervisor_system_prompt)
            + "\n"
            + f"AVAILABLE APPLICATIONS:\n{app_list}"
        )
        self.tool_agent_system_prompt = get_prompt_template(
            name_tool_agent_system_prompt
        )
        self.final_agent_system_prompt = get_prompt_template(
            name_final_agent_system_prompt
        )

        self.graph = StateGraph(SuperSubAgentState)
        self.tools = get_mcp_tools(path_mcp)

        # Add nodes
        self.graph.add_node(
            "supervisor",
            self._call_supervisor,
        )
        self.graph.add_node("tool_broadcaster", self.broadcast)
        self.graph.add_node(
            "final",
            self._call_final,
        )
        for tool in self.tools:
            self.graph.add_node(f"{tool.name}_node", self._call_llm_tool(tool))
            self.graph.add_edge("tool_broadcaster", f"{tool.name}_node")
            self.graph.add_edge(f"{tool.name}_node", "supervisor")

        # Add edges
        self.graph.add_edge(START, "supervisor")
        self.graph.add_conditional_edges(
            "supervisor",
            self._should_call_tool,
            {
                "__end__": "final",
                True: "tool_broadcaster",
            },
        )
        self.graph.add_edge("final", END)

        self.graph = self.graph.compile()

    def _call_supervisor(self, state: SuperSubAgentState) -> SuperSubAgentState:
        messages = [
            SystemMessage(content=self.supervisor_system_prompt),
            HumanMessage(content=state["query"]),
        ]
        if state.get("tool_results", None) is not None:
            messages.append(HumanMessage(content=state["tool_results"]))
        if state.get("plan", None) is not None:
            messages.append(
                HumanMessage(
                    content="Your previous plan was: \n" + state["plan"]
                )
            )
        response = self.supervisor_model.invoke(messages)
        response = extract_json(response.content)
        return {
            "plan": response.get("plan", state["plan"]),
            "end_execution": response.get("end_execution", True),
            "counter": state["counter"] - 1,
        }

    def _call_llm_tool(self, tool):
        def node_function(state: SuperSubAgentState):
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
            if state.get("tool_results", None) is not None:
                messages.append(
                    HumanMessage(
                        content=f""" If your tool was successfully, then don't calle
                        it again. Here are the results of the previous tools: \n TOOL
                        RESULTS:\n{state['tool_results']}"""
                    )
                )
            llm_dict = self.tool_model.invoke(messages)
            llm_dict = extract_json(llm_dict.content)

            if llm_dict["call_tool"]:
                tool_args = llm_dict.get("tool_args") or {}
                if (
                    tool_args.get("interaction_types") is None
                ):  # pydantic doesn't allow None values
                    tool_args["interaction_types"] = ""
                tool_result = run_tool_with_timeout(tool, tool_args, timeout=35)
                return {"tool_results": [str(tool_result)]}
            return {}

        return node_function

    def _call_final(self, state: SuperSubAgentState) -> SuperSubAgentState:
        messages = [
            SystemMessage(content=self.final_agent_system_prompt),
            HumanMessage(content=state["query"]),
            HumanMessage(content=state["plan"]),
            HumanMessage(content=state["tool_results"]),
        ]
        if self.answer_in_markdown:
            messages.append(
                HumanMessage(content="""Answer in markdown format.""")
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

    def invoke(
        self, prompt, counter=1
    ):  # BUG: Monkey patch. We are not able to use a bigger counter because the MCP freezes after multiple calls to the tools
        return self.graph.invoke(
            {
                "query": prompt,
                "counter": counter,
                "plan": "",  # ✅ explicit empty defaults
                "tool_results": [],
                "end_execution": False,
                "messages": "",
            }
        )

    def _should_call_tool(self, state: SuperSubAgentState) -> bool:
        """Check if the supervisor decides to call the tools of not"""
        if state["counter"] < 0 or state["end_execution"]:
            return "__end__"
        else:
            return True

    def broadcast(self, state: SuperSubAgentState) -> SuperSubAgentState:
        pass
