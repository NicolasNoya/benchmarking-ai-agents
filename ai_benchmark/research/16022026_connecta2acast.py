# %%
"""
Simple A2A Client Example
Shows how to connect to an A2A agent programmatically using the a2a library
"""

import asyncio
import logging
from typing import Any
from uuid import uuid4

import httpx
import start
from a2a.client import A2ACardResolver, A2AClient
from a2a.types import (
    MessageSendParams,
    SendMessageRequest,
    SendStreamingMessageRequest,
)

# Configure logging to both console and file
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),  # Console output
        logging.FileHandler("logs/test_client.log"),  # File output
    ],
)
logger = logging.getLogger(__name__)


async def test_agent_connection():
    """Test connecting to and querying an A2A agent"""

    # Your agent URL (change if needed)
    agent_url = "http://localhost:10000"

    async with httpx.AsyncClient(timeout=60.0) as httpx_client:
        logger.info(f"Connecting to agent at {agent_url}...")

        # Step 1: Get the agent card (capabilities)
        resolver = A2ACardResolver(
            httpx_client=httpx_client, base_url=agent_url
        )
        agent_card = await resolver.get_agent_card()

        logger.info(f"Connected to: {agent_card.name}")
        logger.info(f"Description: {agent_card.description}")
        logger.info(f"Streaming support: {agent_card.capabilities.streaming}")

        # Step 2: Create A2A client
        client = A2AClient(httpx_client=httpx_client, agent_card=agent_card)

        # Step 3: Send a message to the agent
        context_id = uuid4().hex
        task_text = "List all applications you have access to"

        logger.info(f"\nSending query: {task_text}")
        logger.info("=" * 60)

        # Prepare message payload
        send_message_payload: dict[str, Any] = {
            "message": {
                "role": "user",
                "parts": [
                    {"kind": "text", "text": task_text},
                ],
                "message_id": uuid4().hex,
                "context_id": context_id,
            },
        }

        # Step 4: Get response (using non-streaming for reliable output)
        logger.info("Sending request...\n")

        request = SendMessageRequest(
            id=str(uuid4()),
            params=MessageSendParams(**send_message_payload),
        )
        response = await client.send_message(request)

        # Extract response using model_dump for reliable access
        response_data = response.model_dump(mode="json", exclude_none=True)
        print("\nResponse Data:")
        print("-" * 70)
        print(response_data)
        print("-" * 70)

        if "result" in response_data:
            result = response_data["result"]

            # Extract from artifacts (where the agent's response is)
            if "artifacts" in result and result["artifacts"]:
                print("=" * 70)
                output_text = ""
                for artifact in result["artifacts"]:
                    if "parts" in artifact:
                        for part in artifact["parts"]:
                            if part.get("kind") == "text" and "text" in part:
                                output_text += part["text"] + "\n"
                                print()
                print("=" * 70)
            else:
                print("(No artifacts in response)")
                logger.debug(f"Response structure: {result.keys()}")
        else:
            print("(No result in response)")
            logger.debug(f"Response: {response_data}")

        logger.info("=" * 60)
        logger.info("✅ Test completed successfully!")
        return output_text


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("🤖 A2A Agent Client Test")
    print("=" * 70 + "\n")

    print("Test 1: Basic agent connection and query")
    print("-" * 70)
    output = asyncio.run(test_agent_connection())
    print("\n" + "=" * 70)
    print("Agent Response:")
    print(output)
    print("=" * 70 + "\n")

    print("\n" + "=" * 70)
    print("📚 Connection Methods:")
    print("=" * 70)
    print("1. Web UI:        http://localhost:12000")
    print("2. Direct HTTP:   POST to http://localhost:10000/v1/messages")
    print("3. Python SDK:    Use A2AClient (this script)")
    print("4. MCP Tools:     Agents call each other via 'request_agent' tool")
    print("=" * 70 + "\n")
