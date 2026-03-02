import os
import base64
from openai import AsyncOpenAI
import asyncio

API_BASE_URL = "http://localhost:8000/v1"

async def test_chat():
    client = AsyncOpenAI(
        api_key="anything",
        base_url=API_BASE_URL
    )

    print("--- Testing Text Completion ---")
    response = await client.chat.completions.create(
        model="gemini-3.0-flash",
        messages=[{"role": "user", "content": "Hello, who are you?"}]
    )
    print(f"Response: {response.choices[0].message.content}")

    print("\n--- Testing Streaming ---")
    stream = await client.chat.completions.create(
        model="gemini-3.0-flash",
        messages=[{"role": "user", "content": "Write a short poem about coding."}],
        stream=True
    )
    print("Response: ", end="")
    async for chunk in stream:
        if chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
    print()

async def test_image(image_path):
    client = AsyncOpenAI(
        api_key="anything",
        base_url=API_BASE_URL
    )

    with open(image_path, "rb") as f:
        base64_image = base64.b64encode(f.read()).decode("utf-8")

    print("\n--- Testing Image Analysis ---")
    response = await client.chat.completions.create(
        model="gemini-3.0-flash",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this image?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
                    },
                ],
            }
        ]
    )
    print(f"Response: {response.choices[0].message.content}")

if __name__ == "__main__":
    asyncio.run(test_chat())
    # asyncio.run(test_image("./test.png"))
