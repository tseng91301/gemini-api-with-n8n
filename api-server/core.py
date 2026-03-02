import os
import asyncio
import json
import time
import uuid
from typing import List, Optional, AsyncGenerator

from gemini_webapi import GeminiClient
from .utils import cleanup_images

client = GeminiClient()

async def init_client():
    psid = os.getenv("GEMINI_PSID")
    psidts = os.getenv("GEMINI_PSIDTS")
    
    if psid and psidts:
        await client.init(psid=psid, psidts=psidts, timeout=60, auto_close=True, auto_refresh=True)
    else:
        await client.init(timeout=60, auto_close=True, auto_refresh=True)
    print("🚀 Gemini Client Initialized")

async def generate_openai_stream(chat_session, prompt: str, model_id: str, images: Optional[List[str]] = None):
    chunk_id = f"chatcmpl-{uuid.uuid4()}"
    created = int(time.time())
    
    try:
        async for chunk in chat_session.send_message_stream(prompt, files=images):
            resp = {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": chunk.text_delta},
                        "finish_reason": None
                    }
                ]
            }
            yield f"data: {json.dumps(resp)}\n\n"
        
        # Send a final stop chunk
        stop_resp = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop"
                }
            ]
        }
        yield f"data: {json.dumps(stop_resp)}\n\n"
    except Exception as e:
        print(f"Error in stream: {e}")
        yield f"data: {json.dumps({'error': str(e)})}\n\n"
    finally:
        cleanup_images(images)

    yield "data: [DONE]\n\n"
