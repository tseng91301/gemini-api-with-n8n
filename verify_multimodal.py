import asyncio
import base64
import httpx
import json

BASE_URL = "http://localhost:8000/v1"

# 1x1 red dot png
DUMMY_IMAGE_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="

async def test_scenario(name, messages):
    print(f"\n>>> Testing Scenario: {name}")
    url = f"{BASE_URL}/chat/completions"
    payload = {
        "model": "gemini-3.0-flash",
        "messages": messages
    }
    
    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(url, json=payload, timeout=60)
            print(f"Status: {response.status_code}")
            if response.status_code == 200:
                data = response.json()
                content = data["choices"][0]["message"]["content"]
                print(f"Response Content: {content[:100]}...")
            else:
                print(f"Error Response: {response.text}")
        except Exception as e:
            print(f"Request Error: {e}")

async def main():
    # Scenario 1: Text + Image (OpenAI style)
    await test_scenario("Text + Image", [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this image?"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{DUMMY_IMAGE_B64}"}}
            ]
        }
    ])

    # Scenario 2: Image Only (Should no longer return 400)
    await test_scenario("Image Only", [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{DUMMY_IMAGE_B64}"}}
            ]
        }
    ])

    # Scenario 5: n8n Specific Field Names
    await test_scenario("n8n Field Names", [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_image",
                    "image_url": f"data:image/png;base64,{DUMMY_IMAGE_B64}"
                }
            ]
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": "What is in this n8n-style image?"
                }
            ]
        }
    ])

if __name__ == "__main__":
    asyncio.run(main())
