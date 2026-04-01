# %%
import os
import sys

from dotenv import load_dotenv

load_dotenv()
# print
print(os.getenv("CAST_MCP_KEY"))
# %%

root_path = os.path.abspath(os.path.join(os.getcwd(), "../.."))
if root_path not in sys.path:
    sys.path.append(root_path)

from ai_benchmark.agents.applicationagent import ApplicationAgent
from ai_benchmark.metrics.llmjudge import LLMJudgeMetric
from ai_benchmark.utils.utils import get_prompt_template

try:
    custom_rubric = get_prompt_template("llmjudge_prompt")
    print("Rubric successfully loaded from prompts/llmjudge_prompt.txt")
except Exception as e:
    custom_rubric = None
    print(f"⚠️ Could not load prompt file, falling back to default. Error: {e}")

# --- MODEL CONFIGURATION ---
agent = ApplicationAgent()

JUDGE_MODEL_NAME = "tngtech/deepseek-r1t2-chimera:free"

print(f"Designated Judge: {JUDGE_MODEL_NAME}")
judge = LLMJudgeMetric(model=JUDGE_MODEL_NAME, rubric=custom_rubric)

# --- EXECUTION ---
print("\n 1. The Agent is working (querying CAST)...")
query = "List the critical CVEs for the application 'HR Managment'."
agent_output = agent.invoke(query)

print(
    f"   (Agent finished. Last message: {agent_output['messages'][-1].content[:60]}...)"
)

# --- EVALUATION ---
print("\n 2. The Judge is auditing the response...")
evaluation = judge.compute(agent_output)

# --- VERDICT ---
print("\n" + "=" * 50)
print("               JUDGE'S VERDICT               ")
print("=" * 50)
print(f"Judge Model    : {JUDGE_MODEL_NAME}")

# UPDATE 1: Print scores out of 10
print(f"Faithfulness   : {evaluation.get('faithfulness')}/10")
print(f"Completeness   : {evaluation.get('completeness')}/10")
print("-" * 50)

if "agent_response" in evaluation:
    print(
        f"CAPTURED AGENT RESPONSE (Preview):\n{evaluation.get('agent_response')[:100]}..."
    )
else:
    print("⚠️ WARNING: Agent response was not found in the output JSON.")

print("=" * 50)

# --- UPDATE 2: Validación Detallada por Métrica ---

print("\n" + "=" * 20 + " 🔍 DETAILED REPORT " + "=" * 20)

# 1. FAITHFULNESS CHECK
f_score = evaluation.get("faithfulness", 0)
f_reason = evaluation.get("faithfulness_reasoning", "No reasoning provided.")

if f_score >= 8:
    print(f"\n✅ FAITHFULNESS: EXCELLENT ({f_score}/10)")
elif f_score >= 5:
    print(f"\n⚠️ FAITHFULNESS: ACCEPTABLE ({f_score}/10)")
else:
    print(f"\n❌ FAITHFULNESS: FAIL ({f_score}/10)")
print(f"   Reasoning: {f_reason}")

print("-" * 50)

# 2. COMPLETENESS CHECK
c_score = evaluation.get("completeness", 0)
c_reason = evaluation.get("completeness_reasoning", "No reasoning provided.")

if c_score >= 8:
    print(f"\n✅ COMPLETENESS: EXCELLENT ({c_score}/10)")
elif c_score >= 5:
    print(f"\n⚠️ COMPLETENESS: ACCEPTABLE ({c_score}/10)")
else:
    print(f"\n❌ COMPLETENESS: FAIL ({c_score}/10)")
print(f"   Reasoning: {c_reason}")

print("=" * 60)

# %%
