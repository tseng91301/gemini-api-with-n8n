import os
import asyncio
import json
import time
import uuid
import base64
from typing import List, Optional, Union, Dict, Any, AsyncGenerator

from fastapi import FastAPI, HTTPException, Request, Depends, UploadFile, File, Form
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
import uvicorn

from gemini_webapi import GeminiClient
from gemini_webapi.constants import Model

# --- Models ---

class Message(BaseModel):
    role: str
    content: Union[str, List[Dict[str, Any]]]

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Message]
    stream: Optional[bool] = False
    temperature: Optional[float] = 1.0
    top_p: Optional[float] = 1.0
    n: Optional[int] = 1
    max_tokens: Optional[int] = None
    stop: Optional[Union[str, List[str]]] = None

class ModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = int(time.time())
    owned_by: str = "google"

class ModelList(BaseModel):
    object: str = "list"
    data: List[ModelCard]

# --- Global State ---

app = FastAPI(title="Gemini OpenAI-Compatible API")
client = GeminiClient()

# Initialize the client at startup
@app.on_event("startup")
async def startup_event():
    # Attempt to initialize with cookies if they exist in environment or use browser-cookie3
    psid = os.getenv("GEMINI_PSID")
    psidts = os.getenv("GEMINI_PSIDTS")
    
    if psid and psidts:
        await client.init(psid=psid, psidts=psidts, timeout=60, auto_close=True, auto_refresh=True)
    else:
        # Fallback to browser cookies
        await client.init(timeout=60, auto_close=True, auto_refresh=True)
    print("🚀 Gemini Client Initialized")

# --- Endpoints ---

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

import tempfile

async def generate_openai_stream(chat_session, prompt: str, model_id: str, images: Optional[List[str]] = None):
    idx = 0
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
        if images:
            for img_path in images:
                try:
                    os.remove(img_path)
                except:
                    pass

    yield "data: [DONE]\n\n"

@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    # Extract the last user message
    last_user_msg = None
    images = []
    
    for msg in reversed(request.messages):
        if msg.role == "user":
            if isinstance(msg.content, str):
                last_user_msg = msg.content
            elif isinstance(msg.content, list):
                text_parts = []
                for part in msg.content:
                    if part.get("type") == "text":
                        text_parts.append(part.get("text", ""))
                    elif part.get("type") == "image_url":
                        url = part.get("image_url", {}).get("url", "")
                        if url.startswith("data:image"):
                            try:
                                # Extract mime type and extension
                                header, encoded = url.split(",", 1)
                                mime_type = header.split(";")[0].split(":")[1]
                                ext = "." + mime_type.split("/")[1]
                                if ext == ".jpeg": ext = ".jpg"
                                
                                base64_data = encoded
                                image_bytes = base64.b64decode(base64_data)
                                
                                # Use tempfile to ensure correct extension
                                with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                                    tmp.write(image_bytes)
                                    images.append(tmp.name)
                            except Exception as e:
                                print(f"Error processing image: {e}")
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
        # Non-streaming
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
            if images:
                for img_path in images:
                    try:
                        os.remove(img_path)
                    except:
                        pass

# Support for direct file upload (non-standard but useful)
@app.post("/v1/files")
async def upload_file(file: UploadFile = File(...)):
    # Standard OpenAI files API usually returns a file ID
    # Here we might just save it locally or prepare it for Gemini
    file_content = await file.read()
    # In gemini_webapi, we usually pass bytes or path directly to send_message
    # For now, let's just acknowledge receipt
    return {
        "id": f"file-{uuid.uuid4()}",
        "object": "file",
        "bytes": len(file_content),
        "created_at": int(time.time()),
        "filename": file.filename,
        "purpose": "fine-tune"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
