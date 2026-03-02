import asyncio
from gemini_webapi import GeminiClient

# 替換成你的 Cookie
# Secure_1PSID = "..."
# Secure_1PSIDTS = "..."

async def main():
    print("🚀 正在初始化 Gemini Client...")
    client = GeminiClient()
    
    # 建議加上 auto_close=True 與 close_delay，讓長時間運行的 Chatbot 更好地管理資源
    await client.init(timeout=30, auto_close=True, close_delay=300, auto_refresh=True)

    print("🧠 正在設定 Coder Agent 系統提示詞 (建立 Custom Gem)...")
    try:
        # 動態建立一個專屬於寫程式的 Gem
        coder_gem = await client.create_gem(
            name="My Expert Coder Agent",
            prompt=(
                "You are an expert software engineer and code assistant. "
                "Always provide clean, efficient, well-structured, and fully-documented code. "
                "Think step-by-step before writing code. "
                "When answering, explain your logic briefly and clearly, and always provide runnable examples."
            ),
            description="A specialized agent for writing, reviewing, and debugging code."
        )
        print("✅ Coder Agent Gem 建立/載入成功！")
    except Exception as e:
        print(f"⚠️ 建立 Gem 時發生錯誤 (可能是同名 Gem 已存在): {e}")
        # 如果發生錯誤，我們嘗試抓取已經存在的同名 Gem
        await client.fetch_gems()
        coder_gem = client.gems.get(name="My Expert Coder Agent")
        if coder_gem:
            print("✅ 已成功載入既有的 Coder Agent Gem！")
        else:
            print("⚠️ 無法載入 Gem，將使用預設設定繼續...")
            coder_gem = None

    print("💬 正在啟動對話工作階段...")
    # 啟動 Chat Session
    # 模型可選: gemini-3.0-pro, gemini-3.0-flash-thinking, gemini-3.0-flash 等
    chat = client.start_chat(
        model="gemini-3.0-flash-thinking", 
        gem=coder_gem
    )

    print("\n==================================================")
    print("👨‍💻 Coder Agent 已啟動！(輸入 'quit' 或 'exit' 結束對話)")
    print("==================================================\n")

    # 進入終端機互動迴圈
    while True:
        user_input = input("You: ")
        if user_input.strip().lower() in ['quit', 'exit']:
            print("👋 結束對話，下次見！")
            break
        
        if not user_input.strip():
            continue

        print("\nAgent: ", end="", flush=True)
        
        try:
            # 使用 send_message_stream 實現串流 (打字機) 效果
            async for chunk in chat.send_message_stream(user_input):
                print(chunk.text_delta, end="", flush=True)
            print("\n" + "-"*50 + "\n")
            
        except Exception as e:
            print(f"\n[發生錯誤]: {e}\n")

if __name__ == "__main__":
    asyncio.run(main())