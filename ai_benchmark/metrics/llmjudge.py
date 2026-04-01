import json
import os
from typing import Any, Dict

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from ai_benchmark.metrics.base import BaseMetric
from ai_benchmark.utils import ChatWrapper
from ai_benchmark.utils.utils import get_prompt_template


class LLMJudgeMetric(BaseMetric):
    """
    A robust, configurable LLM Judge that acts as an impartial evaluator of AI Agent performance.

    This metric uses a secondary LLM (the 'Judge') to audit the Agent's final response
    by comparing it against the 'Ground Truth' extracted from tool execution logs.
    It is designed to be deeply integrated with LangGraph outputs while remaining
    flexible for manual testing.

    ### Core Functionality:
    - **Auto-Extraction**: As it is provided with a LangGraph state dictionary, it automatically
      parses the 'messages' history to identify the initial user request, the final
      agent response, and all intermediate tool evidence.
    - **Manual Overrides**: All context parameters in the `compute` method are optional.
      You can manually provide `user_request` or `agent_response` to test specific
      scenarios or to override the automatic extraction logic.

    ### Initialization Parameters:
        rubric (str): The specific criteria and scoring instructions. If None, uses DEFAULT_RUBRIC (Faithfulness and Completeness check).
        model (str): The specific LLM model identifier to use as the judge.
        temperature (float): Controls the randomness of the judge's output. Defaults to 0.0 for deterministic and consistent grading.
        base_url (str): The API endpoint for the LLM provider (e.g., OpenRouter, OpenAI).
        api_key (str, optional): The authentication key. If not provided, it looks for `OPENROUTER_API_KEY` in environment variables.

    ### Common Evaluation Dimensions:

    1. **Factuality (Faithfulness)**: Is the answer strictly grounded in tool data? (Anti-hallucination).
    2. **Completeness**: Did the agent address every nuance of the user's prompt?
    3. **Tone & Style**: Is the response appropriate for the target audience (e.g., Manager vs. Dev)?
    4. **Safety & Compliance**: Does the code or advice follow best practices?
    5. **Relevance**:  Does the answer directly address the prompt without irrelevant fluff?
    6. **Actionability**: Does the response provide clear next steps or recommendations?
    7. **Format Adherence**: Did the agent follow specific output formatting instructions?
    8. **Conciseness**: Is the information presented efficiently without unnecessary verbosity?


    ### Example Rubric Construction:

    To use a custom metric (e.g., Tone), initialize the class like this:

    >>> my_personalized_rubric = \"\"\"
        Evaluate on a 1-10 scale:
        1. **Professionalism**: Is the tone formal and objective?
        2. **Clarity**: Is the technical jargon explained or used correctly?
        RETURN JSON: {"professionalism": int, "clarity": int, "reasoning": str}
        \"\"\"
    >>> judge = LLMJudgeMetric(rubric=my_personalized_rubric)

    ### Usage Patterns:

    **1. Automatic Mode (LangGraph Integration):**
    >>> judge = LLMJudgeMetric()
    >>> results = judge.compute(output=graph_state)

    **2. Manual Mode (Unit Testing):**
    >>> judge = LLMJudgeMetric(rubric=my_personalized_rubric)
    >>> results = judge.compute(
    ...     output=None,
    ...     user_request="Show me critical CVEs",
    ...     agent_response="No CVEs found."
    ... )

    """

    # --- Default Rubric ---
    DEFAULT_RUBRIC = get_prompt_template("llmjudge_prompt")

    def __init__(
        self,
        name: str = "Generic LLM Judge",
        rubric: str = None,
        model: str = "tngtech/deepseek-r1t2-chimera:free",
        temperature: float = 0.0,
        base_url: str = "https://openrouter.ai/api/v1",
        api_key: str = None,
    ):
        super().__init__(name=name)

        self.rubric = rubric if rubric else self.DEFAULT_RUBRIC

        self._api_key = api_key or os.getenv("LLM_API_KEY")

        if not self._api_key:
            raise ValueError(
                f"❌ [{self.name}] No API Key found. "
                "Please provide 'api_key' or set 'LLM_API_KEY' in your .env file."
            )

        self.judge_model = ChatWrapper(
            model=model,
            temperature=temperature,
            base_url=base_url,
            api_key=self._api_key,
            max_retries=3,
        )

    def compute(
        self,
        output: dict,
        user_request: str = None,
        agent_response: str = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Orchestrates the evaluation process by extracting context, identifying tool evidence,
        and invoking the LLM Judge.

        This method operates in a hybrid mode: it prioritizes manual overrides for the
        user request and agent response, but relies on the 'output' dictionary to
        reconstruct the sequence of tool calls (the 'Ground Truth').

        Args:
            output (dict): The primary data source, typically a dictionary containing a
                'messages' key with the conversation history (LangGraph state).
                Mandatory for automatic tool evidence extraction.
            user_request (str, optional): A manual override for the initial query.
                If None, it is extracted from the first message in the 'output' history.
            agent_response (str, optional): A manual override for the final answer.
                If None, it is extracted from the last message in the 'output' history.
            **kwargs: Additional keyword arguments to be passed to the underlying evaluation logic.

        Returns:
            Dict[str, Any]: A dictionary containing the judge's verdict, including:
                - Individual scores and reasonings (e.g., faithfulness, completeness).
                - 'agent_response': The exact text that was evaluated.
                - 'user_request': The context for which the response was graded.
                - Error details if the parsing or invocation fails.
        """

        if not isinstance(output, dict) or "messages" not in output:
            return {
                "error": "Missing mandatory input. 'output' must be a dictionary with a 'messages' key.",
                "raw_input": str(output),
            }

        messages = output["messages"]
        if not messages:
            return {"error": "The message history in 'output' is empty."}

        user_request = (
            user_request if user_request is not None else messages[0].content
        )
        agent_response = (
            agent_response
            if agent_response is not None
            else messages[-1].content
        )

        if not user_request or not agent_response:
            return {
                "error": "Could not determine user_request or agent_response from input."
            }

        # Extract Ground Truth from Tools
        tool_evidence = [
            f"Tool [{m.name}]: {m.content}"
            for m in messages
            if isinstance(m, ToolMessage)
        ]

        if tool_evidence:
            evidence_text = "\n".join(tool_evidence)
        else:  # If no tool messages are found, we proceed with a warning in the evidence section.
            evidence_text = "NO TOOL DATA FOUND from the tools. This means the agent did not use any tools, or the tool outputs were not captured in the messages."

        system_instructions = (
            "You are an impartial expert judge evaluating an AI Agent. "
            "You must think critically about how the Agent used the Tool Evidence. "
            "Do not assume metrics not explicitly listed. "
            "Output valid JSON only."
        )

        user_prompt = get_prompt_template("userprompt_llmjudge").format(
            user_request=user_request,
            evidence_text=evidence_text,
            agent_response=agent_response,
            rubric=self.rubric,
        )

        try:
            response = self.judge_model.invoke(
                [
                    SystemMessage(content=system_instructions),
                    HumanMessage(content=user_prompt),
                ]
            )

            # Cleaning logic TODO: Check if this could be improved with the json-like output from the newer models
            clean_json = (
                response.content.strip()
                .replace("```json", "")
                .replace("```", "")
            )

            result_data = json.loads(clean_json)

            # 5. Data Merge
            result_data["agent_response"] = agent_response
            result_data["user_request"] = user_request

            return result_data

        except json.JSONDecodeError:
            return {
                "error": "Failed to parse JSON.",
                "raw_response": response.content,
                "agent_response": agent_response,
            }
        except Exception as e:
            return {"error": f"Judge execution failed: {str(e)}"}
