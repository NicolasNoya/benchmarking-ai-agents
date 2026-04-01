# %%
import json
import logging
from datetime import datetime

import start
from utils.utils import get_cast_mcp_session, parse_sse_response

# Set up logging
log_filename = f"quality_insights_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(log_filename),
        logging.StreamHandler(),  # Optional: also print to console
    ],
)
logger = logging.getLogger(__name__)

# Initialize MCP session
session, url, session_id = get_cast_mcp_session()
logger.info(f"✅ Session initialized with ID: {session_id}")

# %%
# Call the quality_insights tool for HR_Management_App
# This tool retrieves quality insights for a specific application in CAST Imaging
# Available nature types: cloud-detection-patterns, green-detection-patterns, cve, structural-flaws, iso-5055

quality_insights_payload = {
    "jsonrpc": "2.0",
    "method": "tools/call",
    "params": {
        "name": "quality_insights",
        "arguments": {
            "application": "HR_Management_App",
            "nature": "cve",  # Required: specify the insight type
            "page": 1,
        },
    },
    "id": 5,
}

logger.info("=" * 80)
logger.info("Calling quality_insights tool for HR_Management_App (CVE)...")
logger.info("=" * 80)
response = session.post(url, json=quality_insights_payload)
logger.info(f"Status: {response.status_code}")

# Parse and display the response
data = parse_sse_response(response.text)
if data:
    logger.info(f"Response:\n{json.dumps(data, indent=2)}")

    # Extract and display quality insights if available
    if "result" in data and "content" in data["result"]:
        content = data["result"]["content"]
        if isinstance(content, list) and len(content) > 0:
            logger.info("✅ Found quality insights:")
            for item in content:
                if item.get("type") == "text":
                    logger.info(f"{item.get('text', '')}")
else:
    logger.error(f"Raw response: {response.text}")

# %%
# Example: Get cloud detection patterns
cloud_insights_payload = {
    "jsonrpc": "2.0",
    "method": "tools/call",
    "params": {
        "name": "quality_insights",
        "arguments": {
            "application": "HR_Management_App",
            "nature": "cloud-detection-patterns",
            "page": 1,
        },
    },
    "id": 6,
}

logger.info("=" * 80)
logger.info("Calling quality_insights tool for HR_Management_App (Cloud patterns)...")
logger.info("=" * 80)
response = session.post(url, json=cloud_insights_payload)
logger.info(f"Status: {response.status_code}")

# Parse and display the response
data = parse_sse_response(response.text)
if data:
    logger.info(f"Response:\n{json.dumps(data, indent=2)}")

    # Extract and display cloud insights if available
    if "result" in data and "content" in data["result"]:
        content = data["result"]["content"]
        if isinstance(content, list) and len(content) > 0:
            logger.info("✅ Found cloud detection patterns:")
            for item in content:
                if item.get("type") == "text":
                    logger.info(f"{item.get('text', '')}")
else:
    logger.error(f"Raw response: {response.text}")

# %%
# Example: Get structural flaws
structural_flaws_payload = {
    "jsonrpc": "2.0",
    "method": "tools/call",
    "params": {
        "name": "quality_insights",
        "arguments": {
            "application": "HR_Management_App",
            "nature": "structural-flaws",
            "page": 1,
        },
    },
    "id": 7,
}

logger.info("=" * 80)
logger.info("Calling quality_insights tool for HR_Management_App (Structural flaws)...")
logger.info("=" * 80)
response = session.post(url, json=structural_flaws_payload)
logger.info(f"Status: {response.status_code}")

# Parse and display the response
data = parse_sse_response(response.text)
if data:
    logger.info(f"Response:\n{json.dumps(data, indent=2)}")

    # Extract and display structural flaws if available
    if "result" in data and "content" in data["result"]:
        content = data["result"]["content"]
        if isinstance(content, list) and len(content) > 0:
            logger.info("✅ Found structural flaws:")
            for item in content:
                if item.get("type") == "text":
                    logger.info(f"{item.get('text', '')}")
else:
    logger.error(f"Raw response: {response.text}")

# %%
# Example: Get green deficiency patterns
green_patterns_payload = {
    "jsonrpc": "2.0",
    "method": "tools/call",
    "params": {
        "name": "quality_insights",
        "arguments": {
            "application": "HR_Management_App",
            "nature": "green-detection-patterns",
            "page": 1,
        },
    },
    "id": 8,
}

logger.info("=" * 80)
logger.info("Calling quality_insights tool for HR_Management_App (Green patterns)...")
logger.info("=" * 80)
response = session.post(url, json=green_patterns_payload)
logger.info(f"Status: {response.status_code}")

# Parse and display the response
data = parse_sse_response(response.text)
if data:
    logger.info(f"Response:\n{json.dumps(data, indent=2)}")

    # Extract and display green patterns if available
    if "result" in data and "content" in data["result"]:
        content = data["result"]["content"]
        if isinstance(content, list) and len(content) > 0:
            logger.info("✅ Found green deficiency patterns:")
            for item in content:
                if item.get("type") == "text":
                    logger.info(f"{item.get('text', '')}")
else:
    logger.error(f"Raw response: {response.text}")


# %%
# Helper function to retrieve quality insights with custom parameters
def get_quality_insights(
    session,
    url,
    application="HR_Management_App",
    nature="cve",
    page=1,
    request_id=None,
):
    """
    Retrieve quality insights for a specific application in CAST Imaging.

    Args:
        session: Authenticated requests.Session with MCP headers
        url: CAST MCP server URL
        application: Application name (default: "HR_Management_App")
        nature: Insight type (required)
                Available types: cloud-detection-patterns, green-detection-patterns,
                                 cve, structural-flaws, iso-5055
        page: Page number for pagination (default: 1)
        request_id: Custom request ID for the JSON-RPC call (default: generated)

    Returns:
        dict: Parsed response data containing quality insights

    Example:
        >>> data = get_quality_insights(session, url, application="HR_Management_App", nature="cve")
    """
    if request_id is None:
        import time

        request_id = int(time.time())

    payload = {
        "jsonrpc": "2.0",
        "method": "tools/call",
        "params": {
            "name": "quality_insights",
            "arguments": {
                "application": application,
                "nature": nature,
                "page": page,
            },
        },
        "id": request_id,
    }

    response = session.post(url, json=payload)

    if response.status_code != 200:
        logger.error(f"❌ Error: Status code {response.status_code}")
        logger.error(f"Response: {response.text}")
        return None

    data = parse_sse_response(response.text)
    return data


# %%
# Example: Using the helper function for ISO-5055 patterns
logger.info("=" * 80)
logger.info("Using helper function to get ISO-5055 quality insights...")
logger.info("=" * 80)

result = get_quality_insights(
    session, url, application="HR_Management_App", nature="iso-5055", page=1
)
if result:
    logger.info("✅ Successfully retrieved ISO-5055 quality insights")
    logger.info(f"Response keys: {list(result.keys())}")

    if "result" in result and "content" in result["result"]:
        content = result["result"]["content"]
        logger.info(f"Content items: {len(content)}")

        for item in content:
            if item.get("type") == "text":
                insights_text = item.get("text", "")
                logger.info(f"Full insights:\n{insights_text}")
else:
    logger.error("❌ Failed to retrieve quality insights")

# %%
