# %%
import json
import os
import sys

from dotenv import load_dotenv

# 1. Setup Environment
load_dotenv()

# Ensure we can import from the root folder
root_path = os.path.abspath(os.path.join(os.getcwd(), "../.."))
if root_path not in sys.path:
    sys.path.append(root_path)

from ai_benchmark.agents.applicationagent import ApplicationAgent
from ai_benchmark.metrics.qa_factuality import QAFactualityMetric

# --- CONFIGURATION ---


# We use a slightly smarter model for QA generation if possible,
# but you can use the same one as your colleague.
QA_MODEL_NAME = "nvidia/nemotron-3-nano-30b-a3b:free"

print(f"🔹 Initializing QA Metric with model: {QA_MODEL_NAME}")

try:
    # Initialize the metric
    # We ask for 3 questions per loop to keep it fast
    qa_metric = QAFactualityMetric(
        model=QA_MODEL_NAME,
        num_questions=3,
        temperature=0.0,  # Strict mode for evaluation
    )
except ValueError as e:
    print(f"\n❌ SETUP ERROR: {e}")
    print(
        "👉 Action: Get an API Key from OpenRouter.ai or OpenAI and add it to .env"
    )
    sys.exit(1)

# Initialize the Agent
agent = ApplicationAgent()

# --- EXECUTION ---
print("\n🤖 1. The Agent is working (querying CAST)...")
query = """
Analyze the application 'HR_Management_App' using all available tools.
Provide a comprehensive technical summary covering:
1. Architecture and Technologies
2. Database interactions
3. Critical Risks (CVEs and Flaws)
4. Cloud Readiness
"""

# We assume the agent returns the standard LangGraph dict: {'messages': [...]}
agent_output = agent.invoke(query)

print(
    f"   (Agent finished. Final Answer length: {len(agent_output['messages'][-1].content)} chars)"
)

# print agent output for debugging
print("\n--- AGENT OUTPUT PREVIEW ---")
print(agent_output["messages"][-1].content[:500] + "...")
print("--- END OF PREVIEW ---")

# --- EVALUATION ---
print("\n⚖️  2. The QA Metric is evaluating (Double-Loop Check)...")
evaluation = qa_metric.compute(agent_output)

# --- REPORTING ---
print("\n" + "=" * 60)
print("              QA METRIC VERDICT              ")
print("=" * 60)

# 1. SCORES
f1 = evaluation.get("score", 0.0)
prec = evaluation.get("precision", 0.0)
rec = evaluation.get("recall", 0.0)

print(f"🏆 F1 SCORE      : {f1:.2f}  (Harmonic Mean)")
print("-" * 30)
print(f"🎯 PRECISION     : {prec:.2f}  (Faithfulness / Anti-Hallucination)")
print(f"📚 RECALL        : {rec:.2f}  (Completeness / Grounding)")

# 2. INTERPRETATION
print("\n" + "=" * 20 + " 🔍 DETAILED REPORT " + "=" * 20)

# Check Precision (Did it lie?)
if prec == 1.0:
    print("\n✅ FAITHFULNESS: PERFECT. No hallucinations detected.")
elif prec >= 0.7:
    print("\n⚠️ FAITHFULNESS: GOOD. Some minor inconsistencies found.")
else:
    print(
        f"\n❌ FAITHFULNESS: FAIL. {int((1-prec)*100)}% of claims verified were unsupported."
    )

# Check Recall (Did it miss info?)
if rec == 1.0:
    print("\n✅ COMPLETENESS: PERFECT. Captured all key facts from tools.")
elif rec >= 0.5:
    print("\n⚠️ COMPLETENESS: PARTIAL. Missed some details from the tools.")
else:
    print("\n❌ COMPLETENESS: POOR. The summary ignored most tool outputs.")

# 3. EVIDENCE (The Questions Generated)
print("-" * 60)
details = evaluation.get("details", {})

print("❓ Questions used for RECALL Check (Source -> Summary):")
for q in details.get("source_questions", []):
    print(f"   - {q}")

print("\n❓ Questions used for PRECISION Check (Summary -> Source):")
for q in details.get("summary_questions", []):
    print(f"   - {q}")

print("=" * 60)

# %%
