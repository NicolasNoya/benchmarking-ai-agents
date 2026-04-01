# %%
import json

import start
from utils.utils import get_cast_mcp_session, parse_sse_response

# %%
session, url, session_id = get_cast_mcp_session()

# %%
# Call the applications tool
tool_payload = {
    "jsonrpc": "2.0",
    "method": "tools/call",
    "params": {"name": "applications", "arguments": {}},
    "id": 3,
}

print("Calling applications tool...")
response = session.post(url, json=tool_payload)
print(f"Status: {response.status_code}")

# Parse and display the response
data = parse_sse_response(response.text)
if data:
    print(f"\nResponse:\n{json.dumps(data, indent=2)}")

    # Extract and display applications if available
    if "result" in data and "content" in data["result"]:
        content = data["result"]["content"]
        if isinstance(content, list) and len(content) > 0:
            print(f"\n✅ Found {len(content)} application(s):")
            for item in content:
                if item.get("type") == "text":
                    print(f"\n{item.get('text', '')}")
else:
    print(f"Raw response: {response.text}")

# %%
# Call the architectural_graph tool for HR_Management_App
arch_graph_payload = {
    "jsonrpc": "2.0",
    "method": "tools/call",
    "params": {
        "name": "architectural_graph",
        "arguments": {
            "application": "HR_Management_App",
            "mode": "nodes",
            "level": "component",
            "layout": "spring",
            "page": 1,
        },
    },
    "id": 4,
}

print("\nCalling architectural_graph tool for HR_Management_App...")
response = session.post(url, json=arch_graph_payload)
print(f"Status: {response.status_code}")

# Parse and display the response
data = parse_sse_response(response.text)
if data:
    print(f"\nResponse:\n{json.dumps(data, indent=2)}")

    # Extract and display architectural graph data if available
    if "result" in data and "content" in data["result"]:
        content = data["result"]["content"]
        if isinstance(content, list) and len(content) > 0:
            for item in content:
                if item.get("type") == "text":
                    print(f"\n✅ Architectural Graph Data:\n{item.get('text', '')}")
else:
    print(f"Raw response: {response.text}")
