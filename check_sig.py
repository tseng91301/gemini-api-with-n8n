import gemini_webapi
import inspect

def print_signature(obj, name):
    try:
        sig = inspect.signature(obj)
        print(f"{name} signature: {sig}")
    except Exception as e:
        print(f"Could not get signature for {name}: {e}")

print_signature(gemini_webapi.ChatSession.send_message, "ChatSession.send_message")
print_signature(gemini_webapi.ChatSession.send_message_stream, "ChatSession.send_message_stream")
print_signature(gemini_webapi.GeminiClient.generate_content, "GeminiClient.generate_content")
