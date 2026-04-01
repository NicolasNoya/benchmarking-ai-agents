# %%
import json

import start
from utils.utils import (
    fetch_tools,
    get_cast_mcp_session,
    get_logger,
    parse_sse_response,
)

# %%
# Create logger
logger = get_logger()

# %%
logger.info("\n" + "=" * 80)
logger.info("MCP SERVER HEALTH CHECK")
logger.info("=" * 80)

# Test 1: Initialize session
logger.info("\n1. Testing session initialization...")
try:
    session, url, session_id = get_cast_mcp_session()
    logger.info(f"   ✅ Session initialized successfully")
    logger.info(f"   URL: {url}")
    logger.info(f"   Session ID: {session_id}")
except Exception as e:
    logger.error(f"   ❌ Failed to initialize session: {e}")
    exit(1)

# %%
# Test 2: Fetch tools list
logger.info("\n2. Testing tools/list endpoint...")
try:
    tools = fetch_tools(session, url)
    logger.info(f"   ✅ Successfully fetched {len(tools)} tools")
    logger.info(f"   Sample tools: {', '.join([t['name'] for t in tools[:5]])}")
except Exception as e:
    logger.error(f"   ❌ Failed to fetch tools: {e}")

# %%
# Test 3: Try a known working tool (quality_insights with ShopizerApp)
logger.info("\n3. Testing a known working tool (quality_insights)...")
test_payload = {
    "jsonrpc": "2.0",
    "method": "tools/call",
    "params": {
        "name": "quality_insights",
        "arguments": {
            "application": "ShopizerApp",
            "nature": "cve",
            "page": 1,
        },
    },
    "id": 99,
}

try:
    response = session.post(url, json=test_payload)
    logger.info(f"   Response status: {response.status_code}")

    data = parse_sse_response(response.text)

    if data:
        if "result" in data:
            logger.info(f"   ✅ Tool call successful - got result")
            if "error" in data.get("result", {}).get("content", [{}])[0].get(
                "text", ""
            ):
                logger.warning(f"   ⚠️  API returned an error in the result")
        elif "error" in data:
            logger.error(f"   ❌ Tool call returned error: {data['error']}")
        else:
            logger.warning(f"   ⚠️  Unexpected response structure")
    else:
        logger.error(f"   ❌ Failed to parse response")

except Exception as e:
    logger.error(f"   ❌ Tool call failed: {e}")

# %%
# Test 4: Try the problematic applications tool
logger.info("\n4. Testing problematic 'applications' tool...")
applications_payload = {
    "jsonrpc": "2.0",
    "method": "tools/call",
    "params": {
        "name": "applications",
        "arguments": {},
    },
    "id": 100,
}

try:
    response = session.post(url, json=applications_payload)
    logger.info(f"   Response status: {response.status_code}")

    data = parse_sse_response(response.text)

    if data:
        if "result" in data and "content" in data["result"]:
            content = data["result"]["content"]
            if isinstance(content, list) and len(content) > 0:
                text_content = content[0].get("text", "")
                if "error" in text_content:
                    logger.error(f"   ❌ API error: {text_content}")
                else:
                    logger.info(f"   ✅ Tool call successful")
        elif "error" in data:
            logger.error(f"   ❌ Tool call returned error: {data['error']}")
    else:
        logger.error(f"   ❌ Failed to parse response")

except Exception as e:
    logger.error(f"   ❌ Tool call failed: {e}")

# %%
logger.info("\n" + "=" * 80)
logger.info("HEALTH CHECK COMPLETE")
logger.info("=" * 80)

# %%
