# %%
import os

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from ai_benchmark.agents.base import BaseAgent
from ai_benchmark.tools import get_mcp_tools
from ai_benchmark.utils import ChatWrapper
from ai_benchmark.utils.utils import get_prompt_template, tool_selector
from langgraph.prebuilt import ToolNode
from concurrent.futures import (
    ThreadPoolExecutor,
    TimeoutError as FuturesTimeoutError,
)
from langchain_core.messages import ToolMessage

load_dotenv()


class TimeoutToolNode(ToolNode):
    def __init__(self, tools, timeout=10, **kwargs):
        super().__init__(tools, **kwargs)
        self.timeout = timeout

    def _run_one(self, tool_call, input_type=None, config=None):
        """Override single tool execution with timeout."""
        tool_name = tool_call["name"]
        tool_input = tool_call["args"]
        tool_call_id = tool_call["id"]
        config = config or {}

        # Find the matching tool
        tool = next(
            (t for t in self.tools_by_name.values() if t.name == tool_name),
            None,
        )

        if tool is None:
            return ToolMessage(
                content=f"Tool '{tool_name}' not found.",
                tool_call_id=tool_call_id,
                name=tool_name,
            )

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(tool.invoke, tool_input, config)
            try:
                result = future.result(timeout=self.timeout)
                return ToolMessage(
                    content=str(result),
                    tool_call_id=tool_call_id,
                    name=tool_name,
                )
            except FuturesTimeoutError:
                return ToolMessage(
                    content=f"Tool '{tool_name}' timed out after {self.timeout}s.",
                    tool_call_id=tool_call_id,
                    name=tool_name,
                )
            except Exception as e:
                return ToolMessage(
                    content=f"Tool '{tool_name}' failed: {str(e)}",
                    tool_call_id=tool_call_id,
                    name=tool_name,
                )


class MCPAgentAtomic(BaseAgent):
    """This agent has access to all the tools availables in the CAST MCP server,
    the graph behind of this agent is the following, every tool will be available
    for one LLM. Thus the graph will be as follows:

    Input ====> LLM (with access to 31 Tools) ===> Output
    """

    def __init__(
        self,
        name: str,
        model: str = os.environ.get("ANTHROPIC_MODEL"),
        base_url: str = os.environ.get("ANTHROPIC_BASE_URL"),
        temperature: float = 0.0,
        path_mcp: str = "../../cast_mcp_tools.yaml",
        answer_in_markdown: bool = True,
    ):
        super().__init__(
            name,
            url=base_url,
            model=model,
            answer_in_markdown=answer_in_markdown,
        )

        self.llm = ChatWrapper(
            model=model,
            base_url=base_url,
            temperature=temperature,
            api_key=os.environ.get("LLM_API_KEY"),
        )
        self.system_prompt = get_prompt_template("mcpagent")
        self.graph = StateGraph(MessagesState)
        self.tools = get_mcp_tools(path_mcp)

        self.model_tools = self.llm.bind_tools(tools=self.tools)

        # Add nodes
        self.graph.add_node(
            "llm_node",
            self.call_llm,
        )

        tool_dict = {}
        for tool in self.tools:
            self.graph.add_node(
                f"{tool.name}_node", TimeoutToolNode([tool], timeout=25)
            )
            tool_dict[tool.name] = f"{tool.name}_node"
            self.graph.add_edge(f"{tool.name}_node", "llm_node")
        tool_dict[END] = END

        # Add edges
        self.graph.add_edge(START, "llm_node")
        self.graph.add_conditional_edges(
            "llm_node",
            tool_selector,
            tool_dict,
        )
        self.graph = self.graph.compile()

    def invoke(self, prompt):
        return self.graph.invoke({"messages": prompt})

    def call_llm(self, state: MessagesState):
        messages = state["messages"]
        if self.system_prompt:
            messages = [SystemMessage(content=self.system_prompt)] + messages
        if self.answer_in_markdown:
            messages.append(
                HumanMessage(
                    content="Answer in markdown format and use bullet points if possible."
                )
            )

        message = self.model_tools.invoke(messages)
        return {"messages": [message]}
