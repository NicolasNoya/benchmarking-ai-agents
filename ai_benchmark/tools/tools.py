"""
Here we will define the tools for the agent to use. There are multiple ways of defining tools for agents,
but we will use LangChain Structured Tools because they define an explicit input schemas defining expected inputs
with descriptions and types. This reduces errors when agents use tools.

How to define a Pydantic Structured Tool:

1. First define a class that inherits from both BaseModel and that describe the input schema.
example:
class MultiplyInput(BaseModel):
    a: int = Field(description="First integer")
    b: int = Field(description="Second integer")

2. Then define the function with the input and output as the class defined above.
example:
def multiply(a: int, b: int) -> int:
    return a * b

3. Finally, create the StructuredTool using the from_function method. Add a description of the tool to help the agent
and specify the input schema using the class defined above.
example:
multiply_tool = StructuredTool.from_function(
    func=multiply,
    name="Multiply",
    description="Multiply two integers",
    args_schema=MultiplyInput,
)
The name of the tool will be given by the name parameter.

"""

import json
from enum import Enum
from typing import List

import yaml
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, create_model

from ai_benchmark.utils.utils import (
    create_cast_mcp_tools_yaml,
    fetch_tools,
    get_cast_mcp_session,
    get_logger,
    get_prompt_template,
    parse_sse_response,
)

# =========================================================================
# Get the prompts
# -------------------------------------------------------------------------
quality_insights_nature_description = get_prompt_template(
    "qualityinsightnaturedescription"
)
quality_insight_tool = get_prompt_template("qualityinsighttool")
# =========================================================================


class QualityInsightsInput(BaseModel):
    class NatureType(
        str, Enum
    ):  # This calss ensures that only valid pattern types can be used
        cloud = "cloud-detection-patterns"
        green = "green-detection-patterns"
        cve = "cve"
        structural = "structural-flaws"
        iso = "iso-5055"

    application: str = Field(
        description="The name of the application to analyze"
    )
    nature: NatureType = Field(description=quality_insights_nature_description)


def quality_insights(
    application: str, nature: QualityInsightsInput.NatureType
) -> dict:
    """
    Call the quality_insights tool to retrieve quality insights for a given application.

    Args:
        application (str): The name of the application to analyze.
        nature (QualityInsightsInput.NatureType): The nature/type of quality insights to retrieve.

    Returns:
        dict: The response from the quality_insights tool.
    """
    session, url, session_id = get_cast_mcp_session()
    logger = get_logger()
    quality_insights_payload = {
        "jsonrpc": "2.0",
        "method": "tools/call",
        "params": {
            "name": "quality_insights",
            "arguments": {
                "application": application,
                "nature": nature.value,  # Required: specify the insight type
                "page": 1,
            },
        },
        "id": 5,
    }

    logger.info("\n" + "=" * 80)
    logger.info(
        f"Calling quality_insights tool for {application} ({nature.value})..."
    )
    logger.info("=" * 80)
    response = session.post(url, json=quality_insights_payload)
    # Parse and display the response
    data = parse_sse_response(response.text)
    logger.info(
        f"Received data from quality_insights tool:\n{json.dumps(data, indent=2)}"
    )

    # Try multiple response structure paths for CAST MCP compatibility
    result = data.get("result", {})
    structured = result.get("structuredContent", {})
    if "content" in structured:
        data_content = structured["content"]
    elif "content" in result:
        data_content = result["content"]
    else:
        # Last-resort: stringify the whole result
        logger.warning(
            "Unexpected response structure, falling back to raw result."
        )
        return json.dumps(result, indent=2)

    return_string = ""
    for ctr in data_content:
        return_string += str(ctr) + "\n"

    return return_string


quality_insights_tool = StructuredTool.from_function(
    func=quality_insights,
    name="Quality_Insights_Tool",
    description=quality_insight_tool,
    args_schema=QualityInsightsInput,
)

# =========================================================================


def get_applications() -> List[str]:
    """
    This tool retrieves the list of available applications in the CAST MCP.
    Returns:
        List[str]: A list of application names.
    """
    logger = get_logger()
    session, url, session_id = get_cast_mcp_session()
    applications_payload = {
        "jsonrpc": "2.0",
        "method": "tools/call",
        "params": {
            "name": "applications",
            "arguments": {},
        },
        "id": 1,
    }
    response = session.post(url, json=applications_payload)
    data = parse_sse_response(response.text)
    if data:
        try:
            content = data["result"]["content"]
            applications = []
            for item in content:
                if item.get("type") == "text":
                    text_content = item.get("text", "")
                    apps_data = json.loads(text_content)
                    if "content" in apps_data:
                        apps_data_content = apps_data["content"]
                        if isinstance(apps_data_content, str):
                            apps_data_content = (
                                apps_data_content.replace("\\n", "")
                                .replace("\\t", "")
                                .replace("\\r", "")
                            )
                            apps_data_content = json.loads(apps_data_content)

                        for app in apps_data_content:
                            app_name = app.get("name", "Unknown")
                            applications.append(app_name)
                            logger.info(f"- {app_name}")
            return applications
        except Exception as e:
            logger.error(f"Error retrieving applications: {e}")
            return []
    else:
        logger.info("No data received from applications tool.")
        return []


list_applications_tool = StructuredTool.from_function(
    func=get_applications,
    name="List_Applications_Tool",
    description="""
    Retrieve the list of available applications in the CAST MCP. 
    Useful for when the user names an application and you need to know what applications are available.
    The user might say the name of the application slightly wrong, so always use this tool to get the correct names.
    This should be the first tool you call when the users asks about applications.
    """,
)


# =========================================================================


def get_mcp_tools(path: str = "cast_mcp_tools.yaml") -> List[StructuredTool]:
    """
    This function returns a list of all the tools available in the CAST MCP.
    Returns:
        List[StructuredTool]: A list of StructuredTool instances for each CAST MCP tool.
    """
    try:
        with open(path, "r") as file:
            config = yaml.safe_load(file)
        server_url = config["cast_mcp_tools"]["url"]
        tools = config["cast_mcp_tools"]["tools"]
    except:
        mcp_session, url, session_id = get_cast_mcp_session()
        ftchd_tools = fetch_tools(mcp_session, url)
        create_cast_mcp_tools_yaml(
            ftchd_tools, url
        )  # Create the YAML file if it doesn't exist
        with open(path, "r") as file:
            config = yaml.safe_load(file)
        server_url = config["cast_mcp_tools"]["url"]
        tools = config["cast_mcp_tools"]["tools"]

    # Create a single authenticated MCP session for all tool calls
    mcp_session, _, _ = get_cast_mcp_session(url=server_url)

    structured_tools = []

    for tool in tools:
        name = tool["name"]
        description = tool["description"]
        schema = tool["inputSchema"]

        # Build Pydantic model from schema
        fields = {}
        for param, props in schema.get("properties", {}).items():
            default = props.get("default", ...)
            typ = str
            if props.get("type") == "integer":
                typ = int
            elif props.get("type") == "object":
                typ = dict

            fields[param] = (typ, default)

        InputModel = create_model(f"{name}_input", **fields)

        def make_func(tool_name, sess, url):
            def func(**kwargs):
                payload = {
                    "jsonrpc": "2.0",
                    "method": "tools/call",
                    "params": {
                        "name": tool_name,
                        "arguments": kwargs,
                    },
                    "id": 1,
                }
                response = sess.post(url, json=payload)
                if not response.text.strip():
                    raise RuntimeError(
                        f"Empty response from MCP server for tool '{tool_name}' "
                        f"(HTTP {response.status_code}). Check authentication."
                    )
                data = parse_sse_response(response.text)
                if data is None:
                    # Fall back to plain JSON if not SSE
                    data = response.json()
                if "error" in data:
                    raise RuntimeError(
                        f"MCP error for '{tool_name}': {data['error']}"
                    )
                return data.get("result", data)

            return func

        structured_tools.append(
            StructuredTool.from_function(
                name=name,
                description=description,
                args_schema=InputModel,
                func=make_func(name, mcp_session, server_url),
            )
        )

    return structured_tools
