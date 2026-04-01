# %%
import json
import os

import requests
import start
import yaml
from dotenv import load_dotenv

load_dotenv()
api_key = os.environ.get("CAST_MCP_KEY")

url = "https://demo-imaging-v3.castsoftware.com/mcp"

# Use a session and set API key in header
session = requests.Session()
session.headers.update(
    {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "x-api-key": api_key,  # API key goes in header!
    }
)

# Step 1: Initialize (no API key in params)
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

print("Step 1: Initialize")
response = session.post(url, json=initialize_payload)
print(f"Status: {response.status_code}")

# Extract session ID from response header
session_id = response.headers.get("mcp-session-id")
print(f"Session ID from header: {session_id}")

# Parse initialize response
if response.status_code == 200 and "data:" in response.text:
    for line in response.text.split("\n"):
        if line.startswith("data:"):
            data = json.loads(line[5:].strip())
            print(f"Response: {json.dumps(data, indent=2)}")

# Step 2: List tools with session ID in header
if session_id:
    print("\n\nStep 2: List tools")

    # Add session ID to headers
    session.headers.update({"mcp-session-id": session_id})

    tool_payload = {
        "jsonrpc": "2.0",
        "method": "tools/list",
        "params": {},  # No sessionId in params
        "id": 2,
    }

    response2 = session.post(url, json=tool_payload)
    print(f"Status: {response2.status_code}")
    # %%
    if response2.status_code == 200 and "data:" in response2.text:
        for line in response2.text.split("\n"):
            if line.startswith("data:"):
                data = json.loads(line[5:].strip())

                # Display tools in a readable format
                if "result" in data and "tools" in data["result"]:
                    tools = data["result"]["tools"]
                    print(f"\n✅ Found {len(tools)} tools:\n")

                    # Save to YAML file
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

                    for i, tool in enumerate(tools, 1):
                        print(f"{i}. {tool['name']}")
                        print(f"   Description: {tool.get('description', 'N/A')}")

                        # Prepare tool data for YAML
                        tool_data = {
                            "name": tool["name"],
                            "description": tool.get("description", "N/A"),
                        }

                        # Display input schema if available
                        if "inputSchema" in tool:
                            schema = tool["inputSchema"]
                            tool_data["inputSchema"] = schema

                            if "properties" in schema:
                                print(f"   Parameters:")
                                for param_name, param_info in schema[
                                    "properties"
                                ].items():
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

                        yaml_output["cast_mcp_tools"]["tools"].append(tool_data)
                        print()

                    # Write to YAML file
                    yaml_file = "cast_mcp_tools.yaml"
                    with open(yaml_file, "w") as f:
                        yaml.dump(
                            yaml_output,
                            f,
                            default_flow_style=False,
                            sort_keys=False,
                            allow_unicode=True,
                        )

                    print(f"\n💾 Tools saved to {yaml_file}")
                else:
                    print(f"Raw response: {json.dumps(data, indent=2)}")
    else:
        print(f"Error: {response2.text}")
