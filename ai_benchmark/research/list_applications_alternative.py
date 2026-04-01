# %%
import json

import start
from utils.utils import get_cast_mcp_session, get_logger, parse_sse_response

# %%
# Create logger
logger = get_logger()

# %%
# Initialize MCP session
session, url, session_id = get_cast_mcp_session()
logger.info(f"✅ Session initialized with ID: {session_id}")

# %%
# Use applications_quality_insights to get applications indirectly
# This tool works by fetching quality insights for ALL applications
applications_insights_payload = {
    "jsonrpc": "2.0",
    "method": "tools/call",
    "params": {
        "name": "applications_quality_insights",
        "arguments": {
            "page": 1,
            "insights": None,  # Fetch all insights
        },
    },
    "id": 1,
}

logger.info("\n" + "=" * 80)
logger.info("Fetching applications via applications_quality_insights tool...")
logger.info("=" * 80)

response = session.post(url, json=applications_insights_payload)
logger.info(f"Status: {response.status_code}")

# Parse and display the response
data = parse_sse_response(response.text)

# %%
if data:
    logger.info(f"Response:\n{json.dumps(data, indent=2)}")

    # Extract application names from quality insights
    if "result" in data and "content" in data["result"]:
        content = data["result"]["content"]
        if isinstance(content, list) and len(content) > 0:
            applications = set()  # Use set to avoid duplicates

            for item in content:
                if item.get("type") == "text":
                    text_content = item.get("text", "")

                    try:
                        insights_data = json.loads(text_content)

                        # Check if there's an error
                        if "error" in insights_data:
                            logger.error(
                                f"\n❌ Error from API: {insights_data['error']}"
                            )
                            break

                        # Extract application names from the insights
                        if "content" in insights_data:
                            for insight in insights_data["content"]:
                                if "application" in insight:
                                    app_name = insight["application"]
                                    if (
                                        isinstance(app_name, dict)
                                        and "name" in app_name
                                    ):
                                        applications.add(app_name["name"])
                                    elif isinstance(app_name, str):
                                        applications.add(app_name)

                    except json.JSONDecodeError as e:
                        logger.error(f"Failed to parse JSON content: {e}")
                        logger.error(f"Raw content: {text_content}")

            if applications:
                applications_list = sorted(list(applications))
                logger.info(f"\n✅ Found {len(applications_list)} application(s):")
                logger.info("\n" + "=" * 80)
                logger.info("APPLICATIONS LIST:")
                logger.info("=" * 80)

                for idx, app_name in enumerate(applications_list, 1):
                    logger.info(f"{idx}. {app_name}")

                # Write to file
                app_names_file = "applications_names.txt"
                with open(app_names_file, "w", encoding="utf-8") as f:
                    for app_name in applications_list:
                        f.write(f"{app_name}\n")

                logger.info(f"\n✅ Application names written to {app_names_file}")
            else:
                logger.warning("No application names found in the insights")
        else:
            logger.warning("No content found in response")
    else:
        logger.warning("No result or content in response")

        # Check if there's an error in the response
        if "error" in data:
            logger.error(f"\n❌ Error in response: {data['error']}")
else:
    logger.error("Failed to parse response")
    logger.error(f"Raw response: {response.text}")

# %%
