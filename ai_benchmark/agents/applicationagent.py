# %%
import os

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from ai_benchmark.agents.base import BaseAgent
from ai_benchmark.tools.tools import (
    list_applications_tool,
    quality_insights_tool,
)
from ai_benchmark.utils import ChatWrapper
from ai_benchmark.utils.utils import get_prompt_template, tool_selector

load_dotenv()


class ApplicationAgent(BaseAgent):
    def __init__(
        self,
        name: str,
        model: str = os.environ.get("ANTHROPIC_MODEL"),
        base_url: str = os.environ.get("ANTHROPIC_BASE_URL"),
        temperature: float = 0.0,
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
        self.system_prompt = get_prompt_template(
            "applicationagent_systemprompt"
        )
        self.graph = StateGraph(MessagesState)
        self.model_tools = self.llm.bind_tools(
            tools=[quality_insights_tool, list_applications_tool]
        )

        # Add nodes
        self.graph.add_node(
            "llm_node",
            self.call_llm,
        )
        self.graph.add_node(
            "quality_tool_node", ToolNode([quality_insights_tool])
        )
        self.graph.add_node(
            "application_tool_node", ToolNode([list_applications_tool])
        )

        # Add edges
        self.graph.add_edge(START, "llm_node")
        self.graph.add_conditional_edges(
            "llm_node",
            tool_selector,
            {
                # Here we map the name of the tool to the node name
                "Quality_Insights_Tool": "quality_tool_node",
                "List_Applications_Tool": "application_tool_node",
                END: END,
            },
        )
        self.graph.add_edge("application_tool_node", "llm_node")
        self.graph.add_edge("quality_tool_node", "llm_node")
        self.graph = self.graph.compile()

    def invoke(self, prompt):
        return self.graph.invoke({"messages": prompt})

    def call_llm(self, state: MessagesState):
        messages = state["messages"]
        if self.system_prompt:
            messages = [SystemMessage(content=self.system_prompt)] + messages
        if self.answer_in_markdown:
            messages = messages + [
                HumanMessage(
                    content="Please answer in markdown format, and use markdown tables if you need to output tabular data."
                )
            ]

        message = self.model_tools.invoke(messages)

        return {"messages": [message]}
