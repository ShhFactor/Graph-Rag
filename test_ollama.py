
import ollama

response = ollama.chat(
    model="qwen2.5:3b",
    messages=[
        {
            "role": "user",
            "content": "hello."
        }
    ]
)

print(response["message"]["content"])
