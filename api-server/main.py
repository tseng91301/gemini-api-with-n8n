import time
import uuid
from typing import List

from fastapi import FastAPI, HTTPException, UploadFile, File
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
async def chat_completions(request: ChatCompletionRequest):
    last_user_msg = None
    images = []
    
    for msg in reversed(request.messages):
        if msg.role == "user":
            if isinstance(msg.content, str):
                last_user_msg = msg.content
            elif isinstance(msg.content, list):
                text_parts = [part.get("text", "") for part in msg.content if part.get("type") == "text"]
                images = process_image_urls(msg.content)
                last_user_msg = "\n".join(text_parts)
            break
            
    if not last_user_msg:
        raise HTTPException(status_code=400, detail="No user message found")

    chat = client.start_chat(model=request.model)
    
    if request.stream:
        return StreamingResponse(
            generate_openai_stream(chat, last_user_msg, request.model, images if images else None),
            media_type="text/event-stream"
        )
    else:
        try:
            response = await chat.send_message(last_user_msg, files=images if images else None)
            return {
                "id": f"chatcmpl-{uuid.uuid4()}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": request.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": response.text
                        },
                        "finish_reason": "stop"
                    }
                ],
                "usage": {
                    "prompt_tokens": -1,
                    "completion_tokens": -1,
                    "total_tokens": -1
                }
            }
        except Exception as e:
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
