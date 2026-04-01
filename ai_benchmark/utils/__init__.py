"""
Utils module — general-purpose helpers and the ChatWrapper factory.

Available from ai_benchmark.utils:
    ChatWrapper              — returns ChatOpenAI or ChatAnthropic based on base_url
    get_logger               — singleton logger setup
    get_prompt_template      — load a prompt template by name
    tool_selector            — LangGraph tool selection helper
    parse_run_outputs_to_messages
    parse_sse_response
    initialize_mcp_session
    fetch_tools
    display_tool_info
    create_cast_mcp_tools_yaml
    get_cast_mcp_session
    get_cve_info
"""

from ai_benchmark.utils.chatwrapper import ChatWrapper
from ai_benchmark.utils.utils import (
    create_cast_mcp_tools_yaml,
    display_tool_info,
    fetch_tools,
    get_cast_mcp_session,
    get_cve_info,
    get_logger,
    get_prompt_template,
    initialize_mcp_session,
    parse_run_outputs_to_messages,
    parse_sse_response,
    tool_selector,
    run_tool_with_timeout,
    run_tool_with_timeout_async,
    extract_json,
    to_styled_dataframe,
)

__all__ = [
    "ChatWrapper",
    "get_logger",
    "get_prompt_template",
    "tool_selector",
    "parse_run_outputs_to_messages",
    "parse_sse_response",
    "initialize_mcp_session",
    "fetch_tools",
    "display_tool_info",
    "create_cast_mcp_tools_yaml",
    "get_cast_mcp_session",
    "get_cve_info",
    "run_tool_with_timeout",
    "run_tool_with_timeout_async",
    "extract_json",
    "to_styled_dataframe",
]
