import asyncio
from gemini_webapi import GeminiClient
from gemini_webapi.constants import Model

async def main():
    client = GeminiClient()
    await client.init(timeout=60, auto_close=True, close_delay=300, auto_refresh=True)
    # response = await client.generate_content("幫我寫一個 javascript 的簡單輸入輸出程式碼", model=Model.G_3_0_FLASH,)
    # print(response.text)
    chat = client.start_chat(model="gemini-3.0-flash")
    response2 = await chat.send_message("What's you language model version? Reply version number only.")
    print(f"Model version (gemini-3.0-flash): {response2.text}")

asyncio.run(main())
