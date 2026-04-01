import os

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from ai_benchmark.agents.base import BaseAgent
from ai_benchmark.tools.tools import quality_insights_tool
from ai_benchmark.utils import ChatWrapper
from ai_benchmark.utils.utils import get_prompt_template

load_dotenv()


class FirstAgent(BaseAgent):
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
        self.system_prompt = get_prompt_template("firstagent_systemprompt")
        self.graph = StateGraph(MessagesState)
        self.model_tools = self.llm.bind_tools(tools=[quality_insights_tool])

        # Add nodes
        self.graph.add_node(
            "llm_node",
            self.call_llm,
        )
        self.graph.add_node(
            "quality_tool_node", ToolNode([quality_insights_tool])
        )

        # Add edges
        self.graph.add_edge(START, "llm_node")
        self.graph.add_conditional_edges(
            "llm_node",
            tools_condition,
            {"tools": "quality_tool_node", END: END},
        )
        self.graph.add_edge("quality_tool_node", "llm_node")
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
