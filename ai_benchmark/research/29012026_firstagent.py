# %%
import json
import logging
from datetime import datetime

import start
from utils.utils import (
    get_cast_mcp_session,
    get_cve_info,
    get_logger,
    parse_sse_response,
)

# %% Create logger
logger = get_logger()
# %%
# Initialize MCP session
session, url, session_id = get_cast_mcp_session()
logger.info(f"✅ Session initialized with ID: {session_id}")

quality_insights_payload = {
    "jsonrpc": "2.0",
    "method": "tools/call",
    "params": {
        "name": "quality_insights",
        "arguments": {
            "application": "ShopizerApp",
            "nature": "green-detection-patterns",  # Required: specify the insight type
            "page": 1,
        },
    },
    "id": 5,
}

logger.info("\n" + "=" * 80)
logger.info("Calling quality_insights tool for HR_Management_App (CVE)...")
logger.info("=" * 80)
response = session.post(url, json=quality_insights_payload)
logger.info(f"Status: {response.status_code}")

# Parse and display the response
data = parse_sse_response(response.text)
logger.info(data)

# Write full output to dedicated file to avoid any truncation
insights_filename = f"full_insights_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

# %%
if data:
    logger.info(f"Response:\n{json.dumps(data, indent=2)}")

    # Extract and display quality insights if available
    if "result" in data and "content" in data["result"]:
        content = data["result"]["content"]
        if isinstance(content, list) and len(content) > 0:
            logger.info("✅ Found quality insights:")

            for item in content:
                if item.get("type") == "text":
                    text_content = item.get("text", "")

                    # Parse the JSON string inside the text field
                    try:
                        insights_data = json.loads(text_content)

                        # Look for CRITICAL CVE
                        if "content" in insights_data:
                            critical_items = [
                                cve
                                for cve in insights_data["content"]
                                if cve.get("criticality", {}).get("id") == "CRITICAL"
                            ]

                            logger.info(
                                f"\nFound {len(critical_items)} CRITICAL CVE(s):"
                            )

                            if critical_items:
                                # Print just the first CRITICAL CVE
                                first_critical = critical_items[0]
                                logger.info("=" * 80)
                                logger.info("FIRST CRITICAL CVE:")
                                logger.info("=" * 80)
                                logger.info(json.dumps(first_critical, indent=2))

                                # Also write to file for reference
                                with open(
                                    insights_filename, "w", encoding="utf-8"
                                ) as f:
                                    f.write("FIRST CRITICAL CVE:\n")
                                    f.write("=" * 80 + "\n")
                                    json.dump(first_critical, f, indent=2)
                                    f.write("\n\n" + "=" * 80 + "\n")
                                    f.write("\nALL CRITICAL CVEs:\n")
                                    f.write("=" * 80 + "\n")
                                    json.dump(critical_items, f, indent=2)

                                logger.info(
                                    f"\nFull critical CVEs written to {insights_filename}"
                                )
                            else:
                                logger.info("No CRITICAL CVEs found")

                    except json.JSONDecodeError as e:
                        logger.error(f"Failed to parse JSON content: {e}")
                        logger.error(f"Raw content: {text_content}")
else:
    logger.error(f"Raw response: {response.text}")

# %%
# Example usage
url = "https://nvd.nist.gov/vuln/detail/CVE-2012-0391"
info = get_cve_info(url)
# %%
print(info.keys())
print(info["CVE_ID"])
print(info["Description"])
print(info["CVSS_v3_Score"])
print(info["Published"])
print(info["Last_Modified"])

# %%
from enum import Enum

from pydantic import BaseModel, Field
