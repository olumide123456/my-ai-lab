print("📢 DEBUG: THE SCRIPT IS STARTING!")

import os
import json
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

# The name of our "Memory Bank" file
MEMORY_FILE = "chat_history.json"

def load_memory():
    """Load the conversation from a file if it exists."""
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r") as f:
            return json.load(f)
    # Default: Start with the Doctor persona
    return [{"role": "system", "content": "You are a professional Medical Doctor."}]

def save_memory(messages):
    """Save the current conversation to a file."""
    with open(MEMORY_FILE, "w") as f:
        json.dump(messages, f, indent=4)

def main():
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    
    # 1. Load history from the file instead of starting fresh
    messages = load_memory()

    print("--- 🩺 MEDICAL CONSULTATION (History Loaded) ---")
    print("(Type 'clear' to reset memory or 'quit' to exit)")

    while True:
        user_text = input("\nYou: ")
        
        if user_text.lower() == "quit":
            # 2. Save everything before we leave
            save_memory(messages)
            print("History saved. Stay healthy!")
            break
        
        if user_text.lower() == "clear":
            messages = [{"role": "system", "content": "You are a professional Medical Doctor."}]
            save_memory(messages)
            print("Memory cleared!")
            continue

        messages.append({"role": "user", "content": user_text})

        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            stream=True
        )

        print("\nDoctor: ", end="", flush=True)
        full_response = ""
        for chunk in completion:
            if chunk.choices[0].delta.content:
                text = chunk.choices[0].delta.content
                print(text, end="", flush=True)
                full_response += text

        messages.append({"role": "assistant", "content": full_response})
        # 3. Save after every turn just in case the power goes out!
        save_memory(messages)
        print()

if __name__ == "__main__":
    main()