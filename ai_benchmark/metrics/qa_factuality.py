import logging
import os
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate

from ai_benchmark.metrics.base import BaseMetric
from ai_benchmark.utils import ChatWrapper
from ai_benchmark.utils.utils import get_prompt_template

logger = logging.getLogger(__name__)


class QAFactualityMetric(BaseMetric):
    """
    A Reference-Free Metric that measures Factuality (Precision) and Completeness (Recall)
    using a Question-Answering (QAGS) approach.

    It integrates with LangGraph outputs to automatically extract 'Ground Truth' (Tool Outputs)
    and 'Candidate Summary' (Agent Response).

    ### Core Logic:
    1. **Recall (Completeness)**: Generates questions from Tool Outputs -> Checks if Agent Response answers them.
    2. **Precision (Faithfulness)**: Generates questions from Agent Response -> Checks if Tool Outputs provide the SAME answer.

    This detects "Hallucinations" (e.g., Summary says "Python", Source says "Java") by
    comparing the answers explicitly.

    ### Initialization Parameters:
        num_questions (int): How many questions to generate per loop. Default 3.
        model (str): The specific LLM model identifier.
        temperature (float): Defaults to 0.0 for deterministic grading.
        base_url (str): API endpoint.
        api_key (str, optional): Authentication key.
    """

    def __init__(
        self,
        name: str = "QA Factuality Metric",
        num_questions: int = 3,
        model: str = "nvidia/nemotron-3-nano-30b-a3b:free",  # Or your preferred default
        temperature: float = 0.0,
        base_url: str = "https://openrouter.ai/api/v1",
        api_key: str = None,
    ):
        super().__init__(name=name)
        self.num_questions = num_questions

        # Robust API Key Handling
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

        self.prompts = {
            "generate": PromptTemplate.from_template(
                get_prompt_template("qa_generate_questions")
            ),
            "answer": PromptTemplate.from_template(
                get_prompt_template("qa_answer_question")
            ),
            "compare": PromptTemplate.from_template(
                get_prompt_template("qa_compare_answers")
            ),
        }

    def _invoke_llm(self, prompt_text: str) -> str:
        """Helper to invoke the LLM with a simple string prompt."""
        try:
            response = self.judge_model.invoke(
                [HumanMessage(content=prompt_text)]
            )
            return response.content.strip()
        except Exception as e:
            logger.error(f"LLM Invocation failed: {e}")
            return "ERROR"

    def _generate_questions(self, context: str, focus: str) -> List[str]:
        """Generates factual questions based on the provided text."""
        prompt = self.prompts["generate"].format(
            num_questions=self.num_questions, focus=focus, context=context
        )
        response = self._invoke_llm(prompt)
        # Basic cleaning to parse the list
        questions = [
            q.strip().lstrip("- ").lstrip("1234567890. ")
            for q in response.split("\n")
            if "?" in q
        ]
        return questions[: self.num_questions]

    def _answer_question(self, question: str, context: str) -> str:
        """Answers a question based on context. Returns 'N/A' if impossible."""
        prompt = self.prompts["answer"].format(
            context=context, question=question
        )
        return self._invoke_llm(prompt)

    def _compare_answers(self, answer_a: str, answer_b: str) -> bool:
        """Checks consistency between two answers."""
        if (
            "N/A" in answer_a
            or "N/A" in answer_b
            or "ERROR" in answer_a
            or "ERROR" in answer_b
        ):
            return False

        prompt = self.prompts["compare"].format(
            answer_a=answer_a, answer_b=answer_b
        )
        response = self._invoke_llm(prompt).upper()
        return "YES" in response

    def compute(
        self,
        output: dict,
        agent_response: str = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Orchestrates the Double-Loop QA Evaluation.
        """
        if not isinstance(output, dict) or "messages" not in output:
            return {"error": "Missing 'messages' in output dictionary."}

        messages = output["messages"]
        if not messages:
            return {"error": "Empty message history."}

        summary_text = (
            agent_response
            if agent_response is not None
            else messages[-1].content
        )

        # Extract Ground Truth (Tool Evidence)
        from langchain_core.messages import ToolMessage

        tool_evidence = [
            f"Tool [{m.name}]: {m.content}"
            for m in messages
            if isinstance(m, ToolMessage)
        ]
        source_text = "\n".join(tool_evidence) if tool_evidence else ""

        if not source_text:
            return {
                "score": 0.0,
                "reason": "No tool evidence found to verify against.",
            }

        logger.info(
            f"--- Starting QA Factuality Eval for: {summary_text[:50]}... ---"
        )

        # ====================================================
        # LOOP 1: RECALL (Coverage)
        # Source -> Questions -> Summary Answers
        # ====================================================
        source_qs = self._generate_questions(
            source_text, "Source Data (Ground Truth)"
        )
        recall_matches = 0

        for q in source_qs:
            ans = self._answer_question(q, summary_text)
            if "N/A" not in ans and "ERROR" not in ans:
                recall_matches += 1

        recall_score = recall_matches / len(source_qs) if source_qs else 0.0

        # ====================================================
        # LOOP 2: PRECISION (Faithfulness)
        # Summary -> Questions -> Consistency Check
        # ====================================================
        summary_qs = self._generate_questions(summary_text, "Candidate Summary")
        precision_matches = 0

        for q in summary_qs:
            ans_summary = self._answer_question(q, summary_text)
            ans_source = self._answer_question(q, source_text)

            if self._compare_answers(ans_summary, ans_source):
                precision_matches += 1
            else:
                logger.debug(
                    f"Hallucination? Q: {q} | Summary: {ans_summary} | Source: {ans_source}"
                )

        precision_score = (
            precision_matches / len(summary_qs) if summary_qs else 0.0
        )

        # ====================================================
        # FINAL SCORING
        # ====================================================
        if (precision_score + recall_score) == 0:
            f1_score = 0.0
        else:
            f1_score = (
                2
                * (precision_score * recall_score)
                / (precision_score + recall_score)
            )

        return {
            "Qa_score": round(f1_score, 2),
            "Qa_precision": round(precision_score, 2),
            "Qa_recall": round(recall_score, 2),
            "details": {
                "source_questions": source_qs,
                "summary_questions": summary_qs,
            },
        }
