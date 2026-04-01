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
# Try applications_dependencies tool - this might work even if applications doesn't
dependencies_payload = {
    "jsonrpc": "2.0",
    "method": "tools/call",
    "params": {
        "name": "applications_dependencies",
        "arguments": {
            "page": 1,
        },
    },
    "id": 1,
}

logger.info("\n" + "=" * 80)
logger.info("Fetching applications via applications_dependencies tool...")
logger.info("=" * 80)

response = session.post(url, json=dependencies_payload)
logger.info(f"Status: {response.status_code}")

# Parse and display the response
data = parse_sse_response(response.text)

# %%
if data:
    logger.info(f"Response received")

    # Extract application names from dependencies
    if "result" in data and "content" in data["result"]:
        content = data["result"]["content"]
        if isinstance(content, list) and len(content) > 0:
            applications = set()  # Use set to avoid duplicates

            for item in content:
                if item.get("type") == "text":
                    text_content = item.get("text", "")

                    try:
                        deps_data = json.loads(text_content)

                        # Check if there's an error
                        if "error" in deps_data:
                            logger.error(f"\n❌ Error from API: {deps_data['error']}")
                            logger.info(
                                "\n💡 The applications_dependencies tool also fails."
                            )
                            logger.info(
                                "   This suggests the CAST Imaging backend is having issues."
                            )
                            logger.info(
                                "   You may need to contact CAST support or check their status page."
                            )
                            break

                        # Extract application names from dependencies data
                        if "content" in deps_data:
                            for dep in deps_data["content"]:
                                # Try to find application names in the dependency structure
                                for key in [
                                    "source",
                                    "from",
                                    "application",
                                    "app",
                                ]:
                                    if key in dep:
                                        app_info = dep[key]
                                        if (
                                            isinstance(app_info, dict)
                                            and "name" in app_info
                                        ):
                                            applications.add(app_info["name"])
                                        elif isinstance(app_info, str):
                                            applications.add(app_info)

                                for key in ["target", "to", "depends_on"]:
                                    if key in dep:
                                        app_info = dep[key]
                                        if (
                                            isinstance(app_info, dict)
                                            and "name" in app_info
                                        ):
                                            applications.add(app_info["name"])
                                        elif isinstance(app_info, str):
                                            applications.add(app_info)

                    except json.JSONDecodeError as e:
                        logger.error(f"Failed to parse JSON content: {e}")
                        logger.error(f"Raw content: {text_content[:500]}...")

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
                logger.warning("No application names found in the dependencies")
                logger.info(
                    "\n💡 If no applications were found, the server may have no dependency data."
                )
                logger.info("   Known working application: ShopizerApp")
        else:
            logger.warning("No content found in response")
    else:
        logger.warning("No result or content in response")

        if "error" in data:
            logger.error(f"\n❌ Error in response: {data['error']}")
else:
    logger.error("Failed to parse response")
    logger.error(f"Raw response: {response.text}")

# %%
# If all else fails, provide a hardcoded fallback based on your previous work
logger.info("\n" + "=" * 80)
logger.info("FALLBACK: Known application from your previous work:")
logger.info("=" * 80)
logger.info("- ShopizerApp (confirmed working with quality_insights)")
logger.info("\nYou can use quality_insights tool with this application name.")

# %%
