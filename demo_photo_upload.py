import asyncio
from gemini_webapi import GeminiClient
from gemini_webapi.constants import Model

async def main():
    client = GeminiClient()
    await client.init(timeout=60, auto_close=True, close_delay=300, auto_refresh=True)
    # response = await client.generate_content("幫我寫一個 javascript 的簡單輸入輸出程式碼", model=Model.G_3_0_FLASH,)
    # print(response.text)
    chat = client.start_chat(model="gemini-3.0-flash")
    response = await client.generate_content(
            "Introduce the contents of these two files. Is there any connection between them?",
            files=["test.png"],
        )
    print(response.text)

asyncio.run(main())
