import asyncio
import os
import time

from typing import Any
from uuid import uuid4

import httpx
from a2a.client import A2ACardResolver, A2AClient
from a2a.types import (
    MessageSendParams,
    SendMessageRequest,
)

from dotenv import load_dotenv
from langsmith import Client

from ai_benchmark.utils.utils import parse_run_outputs_to_messages

load_dotenv()


class A2AAgent:
    def __init__(self, name, url="http://localhost:10000"):
        self.name = name
        self.url = url
        self.langsmith_client = Client()

    def invoke(self, prompt):
        async def ainvoke():
            async with httpx.AsyncClient(timeout=60.0) as httpx_client:
                resolver = A2ACardResolver(
                    httpx_client=httpx_client, base_url=self.url
                )
                agent_card = await resolver.get_agent_card()
                client = A2AClient(
                    httpx_client=httpx_client, agent_card=agent_card
                )
                context_id = uuid4().hex

                send_message_payload: dict[str, Any] = {
                    "message": {
                        "role": "user",
                        "parts": [
                            {"kind": "text", "text": prompt},
                        ],
                        "message_id": uuid4().hex,
                        "context_id": context_id,
                    },
                }
                request = SendMessageRequest(
                    id=str(uuid4()),
                    params=MessageSendParams(**send_message_payload),
                )
                await client.send_message(request)
                time.sleep(10)
                runs = self.langsmith_client.list_runs(
                    project_name=os.getenv("LANGSMITH_PROJECT"),
                    order_by="-start_time",
                    limit=1,
                )
                self.last_run = str(next(runs).trace_id)
                run = self.langsmith_client.read_run(self.last_run).model_dump()
                outputs = run["outputs"]
                message = parse_run_outputs_to_messages(outputs)
                return message

        return asyncio.run(ainvoke())

    def __call__(self, *args, **kwargs):
        output_dict = self.invoke(*args, **kwargs)
        output_dict["langsmith_id"] = self.last_run
        return output_dict
