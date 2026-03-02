import time
from typing import List, Optional, Union, Dict, Any
from pydantic import BaseModel, Field, AliasChoices

class Message(BaseModel):
    role: str
    content: Union[str, List[Dict[str, Any]]]

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Message] = Field(..., validation_alias=AliasChoices('messages', 'input'))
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
