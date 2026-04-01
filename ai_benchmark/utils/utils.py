import json
import re
import logging
import os
import signal
from datetime import datetime
from importlib import resources
from typing import Any

import requests
import yaml
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages import AnyMessage
from pydantic import BaseModel
import threading
from concurrent.futures import (
    ThreadPoolExecutor,
    TimeoutError as FuturesTimeoutError,
)
import asyncio

# Singleton logger instance
_logger_instance = None


def get_logger(output_name=None) -> logging.Logger:
    """
    Set up and return a singleton logger for the utility functions.
    Save the logs in the logs folder.

    Args:
        output_name (str, optional): Custom name for the log file. If None, uses default naming.

    Returns:
        logging.Logger: Singleton logger instance
    """
    global _logger_instance

    # Return existing logger if already initialized
    if _logger_instance is not None:
        return _logger_instance

    # Create log filename
    if output_name:
        log_filename = (
            f"logs/{output_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        )
    else:
        log_filename = f"logs/quality_insights_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    # Ensure logs directory exists
    os.makedirs("logs", exist_ok=True)

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler(),  # Also log to console
        ],
    )

    # Create and store singleton instance
    _logger_instance = logging.getLogger(__name__)

    return _logger_instance


def parse_sse_response(response_text):
    """Parse Server-Sent Events (SSE) response format used by CAST MCP.

    CAST MCP returns responses in SSE format with lines like:
    'event: message\ndata: {"jsonrpc":"2.0",...}'

    Args:
        response_text (str): Raw response text from CAST MCP server

    Returns:
        dict: Parsed JSON data from the SSE response, or None if no data found
    """
    for line in response_text.split("\n"):
        if line.startswith("data:"):
            return json.loads(line[5:].strip())
    return None


def initialize_mcp_session(session, url):
    """Initialize a Model Context Protocol (MCP) session with CAST Imaging server.

    Sends an initialize request with protocol version and client info. The server
    responds with a session ID in the 'mcp-session-id' header that must be used
    for all subsequent requests.

    Args:
        session (requests.Session): Configured requests session with x-api-key header
        url (str): CAST MCP server URL endpoint

    Returns:
        str: Session ID extracted from response header

    Raises:
        Exception: If initialization fails (non-200 status code)
    """
    initialize_payload = {
        "jsonrpc": "2.0",
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "cast-client", "version": "1.0.0"},
        },
        "id": 1,
    }

    response = session.post(url, json=initialize_payload)

    if response.status_code != 200:
        raise Exception(f"Failed to initialize: {response.text}")

    # Extract session ID from response header
    session_id = response.headers.get("mcp-session-id")
    return session_id


def fetch_tools(session, url):
    """Retrieve the complete list of available tools from CAST MCP server.

    Sends a 'tools/list' JSON-RPC request to get all tools with their names,
    descriptions, and input schemas. Session must already be initialized with
    a valid session ID in the headers.

    Args:
        session (requests.Session): Active session with mcp-session-id header
        url (str): CAST MCP server URL endpoint

    Returns:
        list: List of tool dictionaries, each containing:
            - name (str): Tool name
            - description (str): Tool description
            - inputSchema (dict): JSON schema for tool parameters
        Returns empty list if no tools found or request fails

    Raises:
        Exception: If the request fails (non-200 status code)
    """
    tool_payload = {
        "jsonrpc": "2.0",
        "method": "tools/list",
        "params": {},
        "id": 2,
    }

    print("\nFetching tools...")
    response = session.post(url, json=tool_payload)
    print(f"Status: {response.status_code}")

    if response.status_code != 200:
        raise Exception(f"Failed to fetch tools: {response.text}")

    data = parse_sse_response(response.text)
    if data and "result" in data and "tools" in data["result"]:
        return data["result"]["tools"]

    return []


def display_tool_info(tools):
    """Display formatted information about CAST MCP tools in the console.

    Prints a numbered list of tools with their descriptions and parameters.
    For each parameter, shows the type, whether it's required or optional,
    and its description.

    Args:
        tools (list): List of tool dictionaries from fetch_tools()

    Returns:
        None: Output is printed directly to console
    """
    print(f"\n✅ Found {len(tools)} tools:\n")

    for i, tool in enumerate(tools, 1):
        print(f"{i}. {tool['name']}")
        print(f"   Description: {tool.get('description', 'N/A')}")

        if "inputSchema" in tool and "properties" in tool["inputSchema"]:
            schema = tool["inputSchema"]
            print(f"   Parameters:")
            for param_name, param_info in schema["properties"].items():
                required = (
                    "required"
                    if param_name in schema.get("required", [])
                    else "optional"
                )
                param_type = param_info.get("type", "unknown")
                param_desc = param_info.get("description", "")
                print(
                    f"     - {param_name} ({param_type}, {required}): {param_desc}"
                )
        print()


def parse_run_outputs_to_messages(run_outputs):
    """This function takes the raw outputs from a LangSmith run and reconstructs the
    original messages as HumanMessage, AIMessage, or ToolMessage objects.
    This is required to take analyze the conversation history and be
    able to compute the metrics properly.
    """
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
    output_dict = {}
    output_dict["messages"] = messages
    return output_dict


def create_cast_mcp_tools_yaml(tools, url, output_file="cast_mcp_tools.yaml"):
    """Export all CAST MCP tools to a structured YAML file for documentation.

    Creates a comprehensive YAML file containing server metadata and complete
    tool schemas including names, descriptions, and input parameters. Useful
    for documentation, integration planning, and reference.

    Args:
        tools (list): List of tool dictionaries from fetch_tools()
        url (str): CAST MCP server URL (included in metadata)
        output_file (str, optional): Output filename. Defaults to 'cast_mcp_tools.yaml'

    Returns:
        str: Path to the created YAML file

    Example:
        >>> tools = fetch_tools(session, url)
        >>> create_cast_mcp_tools_yaml(tools, url, 'my_tools.yaml')
        💾 Tools saved to my_tools.yaml
        'my_tools.yaml'
    """
    yaml_output = {
        "cast_mcp_tools": {
            "server": "CAST Imaging MCP Server",
            "url": url,
            "version": "2.13.0.2",
            "protocol_version": "2024-11-05",
            "total_tools": len(tools),
            "tools": [],
        }
    }

    for tool in tools:
        tool_data = {
            "name": tool["name"],
            "description": tool.get("description", "N/A"),
        }

        if "inputSchema" in tool:
            tool_data["inputSchema"] = tool["inputSchema"]

        yaml_output["cast_mcp_tools"]["tools"].append(tool_data)

    with open(output_file, "w") as f:
        yaml.dump(
            yaml_output,
            f,
            default_flow_style=False,
            sort_keys=False,
            allow_unicode=True,
        )

    print(f"💾 Tools saved to {output_file}")
    return output_file


def get_cast_mcp_session(
    api_key=None, url="https://demo-imaging-v3.castsoftware.com/mcp"
):
    """Create and initialize a complete CAST MCP session ready for tool calls.

    Convenience function that handles the full authentication flow:
    1. Loads API key from environment or parameter
    2. Creates requests session with proper headers (x-api-key)
    3. Initializes MCP protocol and obtains session ID
    4. Configures session with mcp-session-id header

    The returned session is ready to use with fetch_tools() and other MCP operations.

    Args:
        api_key (str, optional): CAST API key. If not provided, loads from
            CAST_MCP_KEY environment variable in .env file

    Returns:
        tuple: A 3-tuple containing:
            - session (requests.Session): Configured session with all required headers
            - url (str): CAST MCP server URL
            - session_id (str): MCP session ID for reference

    Raises:
        ValueError: If API key not provided and CAST_MCP_KEY not in environment
        Exception: If session initialization fails

    Example:
        >>> session, url, session_id = get_cast_mcp_session()
        Initializing MCP session...
        Status: 200
        Session ID: abc123...
        >>> tools = fetch_tools(session, url)
    """
    if not api_key:
        load_dotenv()
        api_key = os.environ.get("CAST_MCP_KEY")

    if not api_key:
        raise ValueError("CAST_MCP_KEY not found in environment variables")

    # Create session with API key in header
    session = requests.Session()
    session.headers.update(
        {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "x-api-key": api_key,
        }
    )

    # Initialize session
    session_id = initialize_mcp_session(session, url)

    if not session_id:
        raise Exception("Failed to retrieve session ID")

    # Add session ID to headers for subsequent requests
    session.headers.update({"mcp-session-id": session_id})

    return session, url, session_id


def get_cve_info(url: str) -> dict:
    """
    Scrapes a NVD CVE page and returns main information.

    Args:
        url (str): The URL of the CVE page (e.g., https://nvd.nist.gov/vuln/detail/CVE-2016-1000031)

    Returns:
        dict: Information about the CVE, including ID, description, CVSS score, and published date
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/118.0.0.0 Safari/537.36"
    }

    response = requests.get(url, headers=headers)
    if response.status_code != 200:
        raise Exception(f"Failed to fetch page: {response.status_code}")

    soup = BeautifulSoup(response.text, "html.parser")

    # CVE ID
    cve_id_tag = soup.find("span", {"data-testid": "page-header-vuln-id"})
    cve_id = cve_id_tag.text.strip() if cve_id_tag else "N/A"

    # Description
    description_tag = soup.find("p", {"data-testid": "vuln-description"})
    description = description_tag.text.strip() if description_tag else "N/A"

    # CVSS v3 score
    cvss_tag = soup.find("a", {"data-testid": "vuln-cvssv3-panel-score"})
    cvss_score = cvss_tag.text.strip() if cvss_tag else "N/A"

    # Published date
    pub_date_tag = soup.find("span", {"data-testid": "vuln-published-on"})
    published_date = pub_date_tag.text.strip() if pub_date_tag else "N/A"

    # Last modified
    mod_date_tag = soup.find("span", {"data-testid": "vuln-last-modified-on"})
    last_modified = mod_date_tag.text.strip() if mod_date_tag else "N/A"

    return {
        "CVE_ID": cve_id,
        "Description": description,
        "CVSS_v3_Score": cvss_score,
        "Published": published_date,
        "Last_Modified": last_modified,
    }


def get_prompt_template(prompt_name: str) -> str:
    with (
        resources.files("ai_benchmark.prompts")
        .joinpath(f"{prompt_name}.txt")
        .open("r", encoding="utf-8") as f
    ):
        return f.read()


def tool_selector(
    state: list[AnyMessage] | dict[str, Any] | BaseModel,
    messages_key: str = "messages",
):
    """Selects the appropriate tool based on the state."""
    if isinstance(state, list):
        ai_message = state[-1]
    elif (
        isinstance(state, dict) and (messages := state.get(messages_key, []))
    ) or (messages := getattr(state, messages_key, [])):
        ai_message = messages[-1]
    else:
        msg = f"No messages found in input state to tool_edge: {state}"
        raise ValueError(msg)
    if hasattr(ai_message, "tool_calls") and len(ai_message.tool_calls) > 0:
        return ai_message.tool_calls[0]["name"]
    return "__end__"


def extract_json(text: str):
    """
    Extract the first {...} in the string and parse it as JSON.
    Returns {} if no valid JSON found.
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError as e:
            print("JSON parsing failed:", e)
            return {}
    return {}


def run_tool_with_timeout_async(tool, args, timeout=10):
    async def run_tool_with_timeout(tool, args, timeout=10):
        try:
            return await asyncio.wait_for(tool.arun(args), timeout=timeout)
        except asyncio.TimeoutError:
            return f"Tool execution timed out after {timeout}s."
        except Exception as e:
            return f"Tool execution failed: {str(e)}"

    return asyncio.run(run_tool_with_timeout(tool, args, timeout))


import multiprocessing as mp


def run_tool_with_timeout(tool, args, retries=2, timeout=10):
    """Runs a tool with a hard timeout using multiprocessing to ensure that
    even blocking calls can be terminated. Retries the execution a specified
    number of times if it fails or times out.
    """

    def _tool_runner(tool, args, queue):
        try:
            result = tool.run(args)
            queue.put(("success", result))
        except Exception as e:
            queue.put(("error", str(e)))

    def run_tool_with_timeout_inter(tool, args, timeout=10):
        queue = mp.Queue()
        p = mp.Process(target=_tool_runner, args=(tool, args, queue))
        p.start()
        p.join(timeout)

        if p.is_alive():
            p.terminate()  # Terminates the dead process
            p.join()
            return f"Tool execution timed out after {timeout}s."

        if not queue.empty():
            status, result = queue.get()
            if status == "success":
                return result
            else:
                return f"Tool execution failed: {result}"

        return "Tool execution failed: unknown error"

    for i in range(retries):
        res = run_tool_with_timeout_inter(tool, args, timeout)
        if "failed" not in str(res) and "timed out" not in str(res):
            return res
    return f"Tool failed after {retries} retries"


def to_styled_dataframe(benchmark):
    """Given a benchmark object, returns a pandas Styler with color-coded gradients for easy result interpretation.

    - Green/Red gradient: quality metrics (faithfulness, completeness, precision, recall) — higher is better
    - Blue gradient: token counts
    - Yellow/Red gradient: cost and time columns — lower is better
    """
    if not benchmark.benchmark_executed:
        raise ValueError("Benchmarking has not been executed yet.")

    df = benchmark.to_dataframe()

    quality_cols = [
        c
        for c in df.columns
        if any(
            k in c
            for k in ["faithfulness", "completeness", "precision", "recall"]
        )
    ]
    cost_cols = [c for c in df.columns if any(k in c for k in ["cost", "time"])]
    token_cols = [c for c in df.columns if "token" in c]
    numeric_cols = quality_cols + cost_cols + token_cols

    fmt = {c: "{:.4f}" for c in numeric_cols if c in df.columns}

    styled = (
        df.style.background_gradient(
            subset=quality_cols or None, cmap="RdYlGn", vmin=0
        )
        .background_gradient(subset=token_cols or None, cmap="Blues")
        .background_gradient(subset=cost_cols or None, cmap="YlOrRd")
        .format(fmt)
        .set_caption("📊 CAST Agent Benchmark Results")
        .set_table_styles(
            [
                {
                    "selector": "caption",
                    "props": [
                        ("font-size", "16px"),
                        ("font-weight", "bold"),
                        ("text-align", "left"),
                        ("padding-bottom", "8px"),
                    ],
                },
                {
                    "selector": "th",
                    "props": [
                        ("background-color", "#2c3e50"),
                        ("color", "white"),
                        ("font-size", "12px"),
                        ("text-align", "center"),
                        ("padding", "8px 12px"),
                    ],
                },
                {
                    "selector": "td",
                    "props": [
                        ("text-align", "center"),
                        ("padding", "6px 12px"),
                        ("font-size", "12px"),
                    ],
                },
                {
                    "selector": "tr:hover td",
                    "props": [("filter", "brightness(0.92)")],
                },
            ]
        )
        .set_properties(**{"border": "1px solid #ddd"})
    )
    return styled
