# %%
from langsmith import Client

client = Client()
run = client.read_run("46bc0702-cd3e-41ea-bfd5-70f15b41241b").model_dump()
print(run)

# %%
{
    "id": "2dc39228-51df-4608-9b8b-bc4a8f5fcf20",
    "jsonrpc": "2.0",
    "result": {
        "artifacts": [
            {
                "artifactId": "4b27d1c0-4468-4c42-9b24-7c78325576e3",
                "name": "agent_response",
                "parts": [
                    {
                        "kind": "text",
                        "text": "I have access to **8 applications** in the system. Here's the complete list:\n\n## Available Applications\n\n1. **Carddemo**\n   - Latest delivery: June 17, 2025 at 07:22\n   - Delivery ID: Onboarding-202506170722\n\n2. **RecipeApp**\n   - Latest delivery: June 27, 2025 at 07:26\n   - Delivery ID: Onboarding-202506270726\n\n3. **SkillsFundingAgency**\n   - Latest delivery: June 17, 2025 at 08:26\n   - Delivery ID: Onboarding-202506170826\n\n4. **GrandNode**\n   - Latest delivery: June 17, 2025 at 10:00\n   - Delivery ID: Onboarding-202506171000\n\n5. **eCommerce**\n   - Latest delivery: June 23, 2025 at 07:33\n   - Delivery ID: Onboarding-202506230733\n\n6. **eShop**\n   - Latest delivery: June 26, 2025 at 05:24\n   - Delivery ID: Onboarding-202506260524\n\n7. **ShopizerApp**\n   - Latest delivery: July 1, 2025 at 07:06\n   - Delivery ID: Onboarding-202507010706\n\n8. **HR_Management_App**\n   - Latest delivery: October 22, 2025 at 14:08\n   - Delivery ID: Onboarding-202510221408\n\n---\n\nThese applications span various domains including e-commerce (GrandNode, eCommerce, eShop, ShopizerApp), financial services (Carddemo), human resources (HR_Management_App), and other business applications. \n\nWould you like me to provide a detailed architectural overview or analysis of any specific application?",
                    }
                ],
            }
        ],
        "contextId": "1a7c2d7f55bc4a65ad39112ccda8871d",
        "history": [
            {
                "contextId": "1a7c2d7f55bc4a65ad39112ccda8871d",
                "kind": "message",
                "messageId": "46d2a7a7ba7849868c1071a2b95e3af6",
                "parts": [
                    {
                        "kind": "text",
                        "text": "List all applications you have access to",
                    }
                ],
                "role": "user",
                "taskId": "defee8b0-ccc8-4bd8-97ef-69a7e36abb2f",
            },
            {
                "contextId": "1a7c2d7f55bc4a65ad39112ccda8871d",
                "kind": "message",
                "messageId": "b0165486-572b-4823-8d1a-492e5f61caf4",
                "parts": [
                    {"kind": "text", "text": "💭 Analyzing your request..."}
                ],
                "role": "agent",
                "taskId": "defee8b0-ccc8-4bd8-97ef-69a7e36abb2f",
            },
            {
                "contextId": "1a7c2d7f55bc4a65ad39112ccda8871d",
                "kind": "message",
                "messageId": "041b0c02-2a75-4db8-8d32-02401819d720",
                "parts": [
                    {
                        "kind": "text",
                        "text": "🧠 Synthesizing information and preparing quality assessment...",
                    }
                ],
                "role": "agent",
                "taskId": "defee8b0-ccc8-4bd8-97ef-69a7e36abb2f",
            },
            {
                "contextId": "1a7c2d7f55bc4a65ad39112ccda8871d",
                "kind": "message",
                "messageId": "c571d98f-230e-49b7-b8d8-565c304dd65f",
                "parts": [
                    {
                        "kind": "text",
                        "text": "✅ Response grounding verified (score: 0.75)",
                    }
                ],
                "role": "agent",
                "taskId": "defee8b0-ccc8-4bd8-97ef-69a7e36abb2f",
            },
            {
                "contextId": "1a7c2d7f55bc4a65ad39112ccda8871d",
                "kind": "message",
                "messageId": "4c3e06e7-de33-4c27-9ee7-7abd1ae008f2",
                "parts": [
                    {
                        "kind": "text",
                        "text": "✅ Response relevance verified (score: 1.00)",
                    }
                ],
                "role": "agent",
                "taskId": "defee8b0-ccc8-4bd8-97ef-69a7e36abb2f",
            },
            {
                "contextId": "1a7c2d7f55bc4a65ad39112ccda8871d",
                "kind": "message",
                "messageId": "7d576534-2a90-44cf-9103-8655d9a6b549",
                "parts": [
                    {"kind": "text", "text": "🎯 Finalizing response..."}
                ],
                "role": "agent",
                "taskId": "defee8b0-ccc8-4bd8-97ef-69a7e36abb2f",
            },
        ],
        "id": "defee8b0-ccc8-4bd8-97ef-69a7e36abb2f",
        "kind": "task",
        "status": {
            "state": "completed",
            "timestamp": "2026-02-16T10:14:02.027188+00:00",
        },
    },
}
# %%
from langsmith import Client

client = Client()

runs = client.list_runs(
    project_name="CapstoneProject",
    order_by="-start_time",
    limit=1,
)
last_run = next(runs)
print(last_run)
# %%
lst = str(last_run.trace_id)
print(lst)
# %%
client = Client()
run = client.read_run(lst).model_dump()
print(run)
# %%
outputs = run["outputs"]
# %%
from langchain.messages import AIMessage, HumanMessage, ToolMessage


def parse_run_outputs_to_messages(run_outputs):
    messages = []

    # First, reconstruct the human prompts from 'messages'
    for msg in run_outputs.get("messages", []):
        if msg["type"] == "human":
            messages.append(
                HumanMessage(
                    content=msg.get("content", ""),
                    additional_kwargs=msg.get("additional_kwargs", {}),
                    response_metadata=msg.get("response_metadata", {}),
                    id=msg.get("id"),
                )
            )
        elif msg["type"] == "ai":
            messages.append(
                AIMessage(
                    content=msg.get("content", ""),
                    additional_kwargs=msg.get("additional_kwargs", {}),
                    response_metadata=msg.get("response_metadata", {}),
                    id=msg.get("id"),
                )
            )
        elif msg["type"] == "tool":
            messages.append(
                ToolMessage(
                    content=msg.get("content", ""),
                    name=msg.get("name"),
                    id=msg.get("id"),
                    tool_call_id=msg.get("tool_call_id"),
                )
            )
    return messages


# Example usage:
langsmith_outputs = run["outputs"]
parsed_messages = parse_run_outputs_to_messages(langsmith_outputs)

for m in parsed_messages:
    print(type(m), m.content)
# %%
parsed_messages

# %%

{
    "messages": [
        HumanMessage(
            content="give me the list of all the applications",
            additional_kwargs={},
            response_metadata={},
            id="3d801cfc-c0b8-4d91-b395-65f50d95a0f7",
        ),
        AIMessage(
            content="",
            additional_kwargs={"refusal": None},
            response_metadata={
                "token_usage": {
                    "completion_tokens": 140,
                    "prompt_tokens": 807,
                    "total_tokens": 947,
                    "completion_tokens_details": {
                        "accepted_prediction_tokens": None,
                        "audio_tokens": 0,
                        "reasoning_tokens": 150,
                        "rejected_prediction_tokens": None,
                    },
                    "prompt_tokens_details": {
                        "audio_tokens": 0,
                        "cached_tokens": 0,
                    },
                    "cost": 0,
                    "is_byok": False,
                    "cost_details": {
                        "upstream_inference_cost": 0,
                        "upstream_inference_prompt_cost": 0,
                        "upstream_inference_completions_cost": 0,
                    },
                },
                "model_provider": "openai",
                "model_name": "nvidia/nemotron-3-nano-30b-a3b:free",
                "system_fingerprint": None,
                "id": "gen-1771245741-BDQ3gQQn457VdRrqYB4r",
                "finish_reason": "tool_calls",
                "logprobs": None,
            },
            id="lc_run--019c6679-2451-72c0-b266-db94c4e09653-0",
            tool_calls=[
                {
                    "name": "List Applications Tool",
                    "args": {},
                    "id": "call_26ba7db727164212849c5b52",
                    "type": "tool_call",
                }
            ],
            invalid_tool_calls=[],
            usage_metadata={
                "input_tokens": 807,
                "output_tokens": 140,
                "total_tokens": 947,
                "input_token_details": {"audio": 0, "cache_read": 0},
                "output_token_details": {"audio": 0, "reasoning": 150},
            },
        ),
        ToolMessage(
            content='["Carddemo", "RecipeApp", "SkillsFundingAgency", "GrandNode", "eCommerce", "eShop", "ShopizerApp", "HR_Management_App"]',
            name="List Applications Tool",
            id="8d64d172-50b9-47af-a809-23ae7944fc52",
            tool_call_id="call_26ba7db727164212849c5b52",
        ),
        AIMessage(
            content="Here are all the applications that are currently available:\n\n- Carddemo  \n- RecipeApp  \n- SkillsFundingAgency  \n- GrandNode  \n- eCommerce  \n- eShop  \n- ShopizerApp  \n- HR_Management_App  \n\nLet me know if you’d like more details about any of these!",
            additional_kwargs={"refusal": None},
            response_metadata={
                "token_usage": {
                    "completion_tokens": 306,
                    "prompt_tokens": 878,
                    "total_tokens": 1184,
                    "completion_tokens_details": {
                        "accepted_prediction_tokens": None,
                        "audio_tokens": 0,
                        "reasoning_tokens": 278,
                        "rejected_prediction_tokens": None,
                    },
                    "prompt_tokens_details": {
                        "audio_tokens": 0,
                        "cached_tokens": 0,
                    },
                    "cost": 0,
                    "is_byok": False,
                    "cost_details": {
                        "upstream_inference_cost": 0,
                        "upstream_inference_prompt_cost": 0,
                        "upstream_inference_completions_cost": 0,
                    },
                },
                "model_provider": "openai",
                "model_name": "nvidia/nemotron-3-nano-30b-a3b:free",
                "system_fingerprint": None,
                "id": "gen-1771245750-dq2GfdjTIJGMCyFkr60R",
                "finish_reason": "stop",
                "logprobs": None,
            },
            id="lc_run--019c6679-49cc-73f2-85fa-387f67db4360-0",
            tool_calls=[],
            invalid_tool_calls=[],
            usage_metadata={
                "input_tokens": 878,
                "output_tokens": 306,
                "total_tokens": 1184,
                "input_token_details": {"audio": 0, "cache_read": 0},
                "output_token_details": {"audio": 0, "reasoning": 278},
            },
        ),
    ],
    "langsmith_id": UUID("019c6679-244f-71b3-9670-7ac79918e7bf"),
}

# %%
{
    "id": UUID("18de6a53-513c-4793-86a4-4dad2047cd2e"),
    "name": "LangGraph",
    "start_time": datetime.datetime(2026, 2, 16, 12, 51, 40, 459855),
    "run_type": "chain",
    "end_time": datetime.datetime(2026, 2, 16, 12, 52, 19, 363554),
    "extra": {
        "metadata": {
            "LANGSMITH_ENDPOINT": "https://api.smith.langchain.com",
            "LANGSMITH_PROJECT": "CapstoneProject",
            "LANGSMITH_TRACING": "true",
            "ls_run_depth": 0,
            "thread_id": "bf6f57a5-0e0e-40b8-9b90-ace267ab36dd",
        },
        "runtime": {
            "langchain_core_version": "0.3.75",
            "langchain_version": "0.3.27",
            "library": "langchain-core",
            "library_version": "0.3.75",
            "platform": "Linux-6.8.0-94-generic-x86_64-with-glibc2.35",
            "py_implementation": "CPython",
            "runtime": "python",
            "runtime_version": "3.13.0",
            "sdk": "langsmith-py",
            "sdk_version": "0.4.27",
        },
    },
    "error": None,
    "serialized": None,
    "events": [
        {"name": "start", "time": "2026-02-16T12:51:40.459855+00:00"},
        {"name": "end", "time": "2026-02-16T12:52:19.363554+00:00"},
    ],
    "inputs": {
        "messages": [["user", "give me a list with all the applications "]]
    },
    "outputs": {
        "ai_response": "Here's the complete list of applications available in the system:\n\n## Available Applications\n\n| # | Application Name | Latest Delivery Date | Delivery Name |\n|---|------------------|---------------------|---------------|\n| 1 | **Carddemo** | June 17, 2025 07:22 | Onboarding-202506170722 |\n| 2 | **RecipeApp** | June 27, 2025 07:26 | Onboarding-202506270726 |\n| 3 | **SkillsFundingAgency** | June 17, 2025 08:26 | Onboarding-202506170826 |\n| 4 | **GrandNode** | June 17, 2025 10:00 | Onboarding-202506171000 |\n| 5 | **eCommerce** | June 23, 2025 07:33 | Onboarding-202506230733 |\n| 6 | **eShop** | June 26, 2025 05:24 | Onboarding-202506260524 |\n| 7 | **ShopizerApp** | July 1, 2025 07:06 | Onboarding-202507010706 |\n| 8 | **HR_Management_App** | October 22, 2025 14:08 | Onboarding-202510221408 |\n\n**Total: 8 applications**\n\nThese applications span various domains including:\n- **Financial Services**: Carddemo\n- **E-Commerce**: GrandNode, eCommerce, eShop, ShopizerApp\n- **Food & Beverage**: RecipeApp\n- **Government/Public Sector**: SkillsFundingAgency\n- **Human Resources**: HR_Management_App\n\nWould you like me to provide more detailed information about any specific application, such as its architecture, components, dependencies, or quality insights?",
        "applicability_reasoning": "This question has a strong match with the Software Discovery Agent's capabilities. The user is asking for a list of all applications, which directly aligns with the agent's core function of \"comprehensive software application discovery\" and its specific skill of \"Checking Available Application Results.\"\n\nThe question maps well to:\n1. Component Discovery capability - discovering and listing applications\n2. System Understanding capability - identifying what applications exist in a system\n3. Checking Available Application Results skill - explicitly mentioned as one of the agent's skills\n\nThe agent is specialized in software discovery and architectural mapping, and listing applications is a fundamental discovery task. This appears to be a query about retrieving discovered application information, which is within the agent's primary domain.\n\nThe score is 0.85 rather than higher because:\n- The question is somewhat brief and could benefit from more context (which codebase, which system, etc.)\n- It's a straightforward retrieval request rather than a complex analysis task that would fully utilize the agent's advanced capabilities like architectural mapping or pattern identification\n- However, it's still a core function that this agent should handle as part of its application discovery responsibilities",
        "applicability_score": 0.85,
        "applicability_verified": True,
        "file_paths": [],
        "grounding_score": 0.65,
        "grounding_verified": True,
        "messages": [
            {
                "additional_kwargs": {},
                "content": "give me a list with all the applications ",
                "example": False,
                "id": "d1b4c14b-5616-4549-be18-68103edf0189",
                "response_metadata": {},
                "type": "human",
            },
            {
                "additional_kwargs": {},
                "content": [
                    {
                        "caller": {"type": "direct"},
                        "id": "toolu_01A8wS2UKg7TsXUhVukMRGrJ",
                        "input": {"page": 1},
                        "name": "applications",
                        "type": "tool_use",
                    }
                ],
                "example": False,
                "id": "run--c4cc3184-e4aa-4755-8434-e72a6717c27b-0",
                "invalid_tool_calls": [],
                "response_metadata": {
                    "id": "msg_016bAfjC74DDwJARKW21CGct",
                    "model": "claude-sonnet-4-5-20250929",
                    "model_name": "claude-sonnet-4-5-20250929",
                    "stop_reason": "tool_use",
                    "stop_sequence": None,
                    "usage": {
                        "cache_creation": {
                            "ephemeral_1h_input_tokens": 0,
                            "ephemeral_5m_input_tokens": 0,
                        },
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": 0,
                        "inference_geo": "not_available",
                        "input_tokens": 9875,
                        "output_tokens": 51,
                        "server_tool_use": None,
                        "service_tier": "standard",
                    },
                },
                "tool_calls": [
                    {
                        "args": {"page": 1},
                        "id": "toolu_01A8wS2UKg7TsXUhVukMRGrJ",
                        "name": "applications",
                        "type": "tool_call",
                    }
                ],
                "type": "ai",
                "usage_metadata": {
                    "input_token_details": {
                        "cache_creation": 0,
                        "cache_read": 0,
                        "ephemeral_1h_input_tokens": 0,
                        "ephemeral_5m_input_tokens": 0,
                    },
                    "input_tokens": 9875,
                    "output_tokens": 51,
                    "total_tokens": 9926,
                },
            },
            {
                "additional_kwargs": {},
                "content": '{"content":[{"name":"Carddemo","delivery":{"dateTime":"2025-06-17T07:22:00","name":"Onboarding-202506170722"}},{"name":"RecipeApp","delivery":{"dateTime":"2025-06-27T07:26:00","name":"Onboarding-202506270726"}},{"name":"SkillsFundingAgency","delivery":{"dateTime":"2025-06-17T08:26:00","name":"Onboarding-202506170826"}},{"name":"GrandNode","delivery":{"dateTime":"2025-06-17T10:00:00","name":"Onboarding-202506171000"}},{"name":"eCommerce","delivery":{"dateTime":"2025-06-23T07:33:00","name":"Onboarding-202506230733"}},{"name":"eShop","delivery":{"dateTime":"2025-06-26T05:24:00","name":"Onboarding-202506260524"}},{"name":"ShopizerApp","delivery":{"dateTime":"2025-07-01T07:06:00","name":"Onboarding-202507010706"}},{"name":"HR_Management_App","delivery":{"dateTime":"2025-10-22T14:08:00","name":"Onboarding-202510221408"}}],"metadata":{"current_page":1,"total_pages":1,"items_per_page":100,"total_items":8,"has_next":false,"has_previous":false},"description":"List of applications"}',
                "id": "58ccbc63-d1d2-49a3-98b1-a46dfeb5f52a",
                "name": "applications",
                "response_metadata": {},
                "status": "success",
                "tool_call_id": "toolu_01A8wS2UKg7TsXUhVukMRGrJ",
                "type": "tool",
            },
            {
                "additional_kwargs": {},
                "content": "Here's the complete list of applications available in the system:\n\n## Available Applications\n\n| # | Application Name | Latest Delivery Date | Delivery Name |\n|---|------------------|---------------------|---------------|\n| 1 | **Carddemo** | June 17, 2025 07:22 | Onboarding-202506170722 |\n| 2 | **RecipeApp** | June 27, 2025 07:26 | Onboarding-202506270726 |\n| 3 | **SkillsFundingAgency** | June 17, 2025 08:26 | Onboarding-202506170826 |\n| 4 | **GrandNode** | June 17, 2025 10:00 | Onboarding-202506171000 |\n| 5 | **eCommerce** | June 23, 2025 07:33 | Onboarding-202506230733 |\n| 6 | **eShop** | June 26, 2025 05:24 | Onboarding-202506260524 |\n| 7 | **ShopizerApp** | July 1, 2025 07:06 | Onboarding-202507010706 |\n| 8 | **HR_Management_App** | October 22, 2025 14:08 | Onboarding-202510221408 |\n\n**Total: 8 applications**\n\nThese applications span various domains including:\n- **Financial Services**: Carddemo\n- **E-Commerce**: GrandNode, eCommerce, eShop, ShopizerApp\n- **Food & Beverage**: RecipeApp\n- **Government/Public Sector**: SkillsFundingAgency\n- **Human Resources**: HR_Management_App\n\nWould you like me to provide more detailed information about any specific application, such as its architecture, components, dependencies, or quality insights?",
                "example": False,
                "id": "run--b16a5bde-307e-40ea-8c5f-f8a16894bc81-0",
                "invalid_tool_calls": [],
                "response_metadata": {
                    "id": "msg_013fuirMvkMR5J7MWQPT5sWr",
                    "model": "claude-sonnet-4-5-20250929",
                    "model_name": "claude-sonnet-4-5-20250929",
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {
                        "cache_creation": {
                            "ephemeral_1h_input_tokens": 0,
                            "ephemeral_5m_input_tokens": 0,
                        },
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": 0,
                        "inference_geo": "not_available",
                        "input_tokens": 10315,
                        "output_tokens": 462,
                        "server_tool_use": None,
                        "service_tier": "standard",
                    },
                },
                "tool_calls": [],
                "type": "ai",
                "usage_metadata": {
                    "input_token_details": {
                        "cache_creation": 0,
                        "cache_read": 0,
                        "ephemeral_1h_input_tokens": 0,
                        "ephemeral_5m_input_tokens": 0,
                    },
                    "input_tokens": 10315,
                    "output_tokens": 462,
                    "total_tokens": 10777,
                },
            },
        ],
        "relevance_score": 1.0,
        "relevance_verified": True,
        "structured_response": {
            "message": "Here's the complete list of applications available in the system:\n\n## Available Applications\n\n| # | Application Name | Latest Delivery Date | Delivery Name |\n|---|------------------|---------------------|---------------|\n| 1 | **Carddemo** | June 17, 2025 07:22 | Onboarding-202506170722 |\n| 2 | **RecipeApp** | June 27, 2025 07:26 | Onboarding-202506270726 |\n| 3 | **SkillsFundingAgency** | June 17, 2025 08:26 | Onboarding-202506170826 |\n| 4 | **GrandNode** | June 17, 2025 10:00 | Onboarding-202506171000 |\n| 5 | **eCommerce** | June 23, 2025 07:33 | Onboarding-202506230733 |\n| 6 | **eShop** | June 26, 2025 05:24 | Onboarding-202506260524 |\n| 7 | **ShopizerApp** | July 1, 2025 07:06 | Onboarding-202507010706 |\n| 8 | **HR_Management_App** | October 22, 2025 14:08 | Onboarding-202510221408 |\n\n**Total: 8 applications**\n\nThese applications span various domains including:\n- **Financial Services**: Carddemo\n- **E-Commerce**: GrandNode, eCommerce, eShop, ShopizerApp\n- **Food & Beverage**: RecipeApp\n- **Government/Public Sector**: SkillsFundingAgency\n- **Human Resources**: HR_Management_App\n\nWould you like me to provide more detailed information about any specific application, such as its architecture, components, dependencies, or quality insights?",
            "status": "completed",
        },
        "tool_content": '{"content":[{"name":"Carddemo","delivery":{"dateTime":"2025-06-17T07:22:00","name":"Onboarding-202506170722"}},{"name":"RecipeApp","delivery":{"dateTime":"2025-06-27T07:26:00","name":"Onboarding-202506270726"}},{"name":"SkillsFundingAgency","delivery":{"dateTime":"2025-06-17T08:26:00","name":"Onboarding-202506170826"}},{"name":"GrandNode","delivery":{"dateTime":"2025-06-17T10:00:00","name":"Onboarding-202506171000"}},{"name":"eCommerce","delivery":{"dateTime":"2025-06-23T07:33:00","name":"Onboarding-202506230733"}},{"name":"eShop","delivery":{"dateTime":"2025-06-26T05:24:00","name":"Onboarding-202506260524"}},{"name":"ShopizerApp","delivery":{"dateTime":"2025-07-01T07:06:00","name":"Onboarding-202507010706"}},{"name":"HR_Management_App","delivery":{"dateTime":"2025-10-22T14:08:00","name":"Onboarding-202510221408"}}],"metadata":{"current_page":1,"total_pages":1,"items_per_page":100,"total_items":8,"has_next":false,"has_previous":false},"description":"List of applications"}',
        "user_question": "give me a list with all the applications ",
    },
    "reference_example_id": None,
    "parent_run_id": None,
    "tags": [],
    "attachments": {},
    "session_id": UUID("59b95f71-42d1-4879-9856-46a599472226"),
    "child_run_ids": [
        UUID("b3b149b7-18b8-4590-aea1-4be4727ce6fc"),
        UUID("8e4c0d36-65d8-4de1-9e4c-b6db6b82cd36"),
        UUID("f731dd09-8a91-4ea4-9e2d-4c614458cd9f"),
        UUID("820fd077-1a89-453b-a90b-9c904648d2db"),
        UUID("ab66aa9d-7019-4adc-a779-9a5bde7da715"),
        UUID("b3c9e80a-fd27-420e-b780-72c983dd87be"),
        UUID("2c61d5b5-92ba-40a7-8c6f-b3bb221acad8"),
        UUID("3fb4d490-4302-4db5-8813-1813d725e269"),
        UUID("799a1b87-d109-4015-aff6-da877c7e3d04"),
        UUID("06f41288-a22d-45bf-9e0a-eb7afd0a2036"),
        UUID("5aa35557-9cf9-4b4a-aef0-d2203389f2ef"),
        UUID("e909b67e-8e1d-4ce3-a20b-2f338afc831b"),
        UUID("b4fa0391-9b43-4120-9c53-6058275f467a"),
        UUID("acdb03c2-d6df-4694-ac6e-24f2abb6e922"),
        UUID("c4cc3184-e4aa-4755-8434-e72a6717c27b"),
        UUID("d8cd8e5e-408c-4570-bc8e-17a5cab1b59d"),
        UUID("7ce40b7b-b3ec-4510-b33c-01f677a23585"),
        UUID("8fcd3f87-dcb5-478f-b6eb-50df2261793f"),
        UUID("177e280d-7eef-41c0-b02c-d282cc9372ce"),
        UUID("c6d83431-8e57-459e-8b05-1164b5daeaf6"),
        UUID("55b007ee-91d7-49e7-84ea-d5e153301832"),
        UUID("1feb6c13-8146-496c-b403-88ac80c89dfa"),
        UUID("206409e6-1220-41aa-a74e-4a801a2f464a"),
        UUID("b16a5bde-307e-40ea-8c5f-f8a16894bc81"),
        UUID("e3e1ac33-b5e3-44d0-ade1-049996d924ea"),
        UUID("0aed8288-3b6c-482e-96b0-e8cfab8a96fb"),
        UUID("6531cdb0-41ec-4aca-ab50-05404c1a59ff"),
        UUID("1ff1fdbb-8b38-4eac-9942-452f426ea220"),
        UUID("ab604386-dfaa-4de6-a0e5-f0bb08ed26c8"),
        UUID("9bbd8217-ec58-437a-80f6-921b6a153d7f"),
        UUID("21c88a68-0faa-4fd5-a681-ae2ce40e85fd"),
        UUID("6614fe3e-a4be-4084-9806-7f0fe7b22857"),
        UUID("2ca01d0b-d390-4a92-9862-38343bb21384"),
        UUID("87f9574f-60f8-4b45-a36b-8c424ef30da2"),
        UUID("ef768999-98d4-4831-95bd-37d858c9cbef"),
        UUID("01d04b1b-571e-4cb6-8b6b-39ed602b600e"),
        UUID("d4ae80cd-30a2-4779-8c00-cac827ef64b4"),
        UUID("6a8e98a6-1706-44f1-91ec-89dcf619d5b1"),
        UUID("4b3b359c-c8b7-424e-a38f-02bf6f52675d"),
        UUID("51e58015-6e9d-4192-949b-6fce50372542"),
        UUID("e6643467-aef2-499d-b968-51a7fa5da750"),
        UUID("02dcc9a6-ff35-4f87-8b34-26a95dc7075c"),
        UUID("7b0feec6-eed8-45b4-8d98-96bc73f164e6"),
        UUID("7ff72917-bc82-4dbc-8f16-b3d709d48e9f"),
    ],
    "child_runs": None,
    "feedback_stats": None,
    "app_path": "/o/3337211b-eb12-56a8-b835-758d7774a8a4/projects/p/59b95f71-42d1-4879-9856-46a599472226/r/18de6a53-513c-4793-86a4-4dad2047cd2e?trace_id=18de6a53-513c-4793-86a4-4dad2047cd2e&start_time=2026-02-16T12:51:40.459855",
    "manifest_id": None,
    "status": "success",
    "prompt_tokens": 26423,
    "completion_tokens": 1622,
    "total_tokens": 28045,
    "prompt_token_details": {
        "cache_creation": 0,
        "cache_read": 0,
        "ephemeral_1h_input_tokens": 0,
        "ephemeral_5m_input_tokens": 0,
    },
    "completion_token_details": {},
    "first_token_time": None,
    "total_cost": Decimal("0.103599"),
    "prompt_cost": Decimal("0.079269"),
    "completion_cost": Decimal("0.02433"),
    "prompt_cost_details": {
        "cache_read": Decimal("0.0"),
        "ephemeral_1h_input_tokens": Decimal("0.0"),
        "ephemeral_5m_input_tokens": Decimal("0.0"),
    },
    "completion_cost_details": {},
    "parent_run_ids": [],
    "trace_id": UUID("18de6a53-513c-4793-86a4-4dad2047cd2e"),
    "dotted_order": "20260216T125140459855Z18de6a53-513c-4793-86a4-4dad2047cd2e",
    "in_dataset": False,
}
