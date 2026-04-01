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
# Call the applications tool to list all applications
applications_payload = {
    "jsonrpc": "2.0",
    "method": "tools/call",
    "params": {
        "name": "applications",
        "arguments": {},
    },
    "id": 1,
}

logger.info("\n" + "=" * 80)
logger.info("Fetching all available applications...")
logger.info("=" * 80)

response = session.post(url, json=applications_payload)
logger.info(f"Status: {response.status_code}")

# Parse and display the response
data = parse_sse_response(response.text)

# %%
if data:
    logger.info(f"Response:\n{json.dumps(data, indent=2)}")

    # Extract and display applications if available
    if "result" in data and "content" in data["result"]:
        content = data["result"]["content"]
        if isinstance(content, list) and len(content) > 0:
            logger.info("\n✅ Found applications:")

            for item in content:
                if item.get("type") == "text":
                    text_content = item.get("text", "")

                    # Parse the JSON string inside the text field
                    try:
                        apps_data = json.loads(text_content)

                        # Display applications
                        if "content" in apps_data:
                            applications = apps_data["content"]

                            logger.info(f"\nTotal applications: {len(applications)}")
                            logger.info("\n" + "=" * 80)
                            logger.info("APPLICATIONS LIST:")
                            logger.info("=" * 80)

                            for idx, app in enumerate(applications, 1):
                                logger.info(f"\n{idx}. {app.get('name', 'Unknown')}")
                                logger.info(f"   ID: {app.get('id', 'N/A')}")
                                if "description" in app:
                                    logger.info(f"   Description: {app['description']}")
                                logger.info("-" * 80)

                            # Write full list to file
                            output_filename = "applications_list.json"
                            with open(output_filename, "w", encoding="utf-8") as f:
                                json.dump(applications, f, indent=2)

                            logger.info(
                                f"\n✅ Full applications list written to {output_filename}"
                            )

                            # Create a simple text list
                            app_names_file = "applications_names.txt"
                            with open(app_names_file, "w", encoding="utf-8") as f:
                                for app in applications:
                                    f.write(f"{app.get('name', 'Unknown')}\n")

                            logger.info(
                                f"✅ Application names written to {app_names_file}"
                            )

                    except json.JSONDecodeError as e:
                        logger.error(f"Failed to parse JSON content: {e}")
                        logger.error(f"Raw content: {text_content}")

                        # If it's an error message, display it
                        if "error" in text_content:
                            logger.error(f"\n❌ Error from API: {text_content}")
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
