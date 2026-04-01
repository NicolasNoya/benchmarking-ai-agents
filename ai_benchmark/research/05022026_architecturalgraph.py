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
