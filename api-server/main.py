import time
import uuid
from typing import List

from fastapi import FastAPI, HTTPException, UploadFile, File, Request
from fastapi.responses import StreamingResponse

from .models import ChatCompletionRequest, ModelList, ModelCard
from .core import client, init_client, generate_openai_stream
from .utils import process_image_urls, cleanup_images

app = FastAPI(title="Gemini OpenAI-Compatible API")

@app.on_event("startup")
async def startup_event():
    await init_client()

@app.get("/v1/models", response_model=ModelList)
async def list_models():
    models = [
        ModelCard(id="gemini-3.0-pro"),
        ModelCard(id="gemini-3.0-flash"),
        ModelCard(id="gemini-3.0-flash-thinking"),
        ModelCard(id="gemini-2.0-pro-exp"),
        ModelCard(id="gemini-2.0-flash-exp"),
    ]
    return ModelList(data=models)

@app.post("/v1/chat/completions")
@app.post("/v1/responses")
@app.post("/v1/completions")
async def chat_completions(request: Request, completion_request: ChatCompletionRequest):
    images = []
    # n8n often sends images and text as separate consecutive user messages.
    # We aggregate all consecutive user messages from the end of the history.
    user_messages = []
    for msg in reversed(completion_request.messages):
        if msg.role == "user":
            user_messages.append(msg)
        else:
            # Stop if we hit a non-user message (assistant or system)
            break
    
    # Process from oldest to newest to preserve text order
    text_parts = []
    for msg in reversed(user_messages):
        print(f"DEBUG: Processing user message content: {msg.content}")
        if isinstance(msg.content, str):
            text_parts.append(msg.content)
        elif isinstance(msg.content, list):
            for part in msg.content:
                p_type = part.get("type")
                if p_type in ["text", "input_text"]:
                    text_parts.append(part.get("text", ""))
                elif p_type in ["image_url", "input_image"]:
                    # These will be processed by process_image_urls below
                    pass
            images.extend(process_image_urls(msg.content))

    last_user_msg = " ".join(text_parts).strip()
    
    # If there's no text but there are images, use a space as a placeholder
    if not last_user_msg and images:
        last_user_msg = " "
            
    if not last_user_msg and not images:
        raise HTTPException(status_code=400, detail="No user message found")

    print(f"DEBUG: Processing request for model {completion_request.model} via {request.url.path}")
    chat = client.start_chat(model=completion_request.model)
    
    if completion_request.stream:
        return StreamingResponse(
            generate_openai_stream(chat, last_user_msg, completion_request.model, images if images else None),
            media_type="text/event-stream"
        )
    else:
        try:
            response = await chat.send_message(last_user_msg, files=images if images else None)
            
            if "/v1/responses" in request.url.path:
                # OpenAI Responses API (v2) - n8n uses this by default in newer versions
                res_data = {
                    "id": f"resp-{uuid.uuid4()}",
                    "object": "response",
                    "status": "completed",
                    "model": completion_request.model,
                    "output": [
                        {
                            "id": f"item-{uuid.uuid4()}",
                            "object": "response.item",
                            "type": "message",
                            "status": "completed",
                            "message": {
                                "role": "assistant",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": response.text
                                    }
                                ]
                            }
                        }
                    ],
                    "usage": {
                        "total_tokens": 20,
                        "input_tokens": 10,
                        "output_tokens": 10
                    }
                }
            else:
                # Standard Chat Completions (v1)
                res_data = {
                    "id": f"chatcmpl-{uuid.uuid4()}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": completion_request.model,
                    "system_fingerprint": "fp_gemini",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": response.text,
                                "tool_calls": [],
                                "refusal": None
                            },
                        "logprobs": None,
                        "finish_reason": "stop"
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 10,
                        "total_tokens": 20,
                        "prompt_tokens_details": {"cached_tokens": 0},
                        "completion_tokens_details": {
                            "reasoning_tokens": 0,
                            "accepted_prediction_tokens": 0,
                            "rejected_prediction_tokens": 0
                        }
                    }
                }
            return res_data
        except Exception as e:
            print(f"Error in chat_completions: {e}")
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            cleanup_images(images)

@app.post("/v1/files")
async def upload_file(file: UploadFile = File(...)):
    file_content = await file.read()
    return {
        "id": f"file-{uuid.uuid4()}",
        "object": "file",
        "bytes": len(file_content),
        "created_at": int(time.time()),
        "filename": file.filename,
        "purpose": "fine-tune"
    }
