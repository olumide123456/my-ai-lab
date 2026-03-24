import os
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
import numpy as np

load_dotenv()

# 1. Setup the Brains (LLM and Embeddings)
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
embed_model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. Load and Index the Knowledge Base
with open("medical_facts.txt", "r") as f:
    facts = f.readlines()
fact_embeddings = embed_model.encode(facts)

def get_context(query):
    query_emb = embed_model.encode([query])[0]
    similarities = [np.dot(query_emb, f_emb) / (np.linalg.norm(query_emb) * np.linalg.norm(f_emb)) for f_emb in fact_embeddings]
    return facts[np.argmax(similarities)]

def main():
    print("--- 🩺 RAG DOCTOR IS ONLINE ---")
    user_q = input("\nPatient: ")

    # RETRIEVAL STEP
    relevant_fact = get_context(user_q)
    print(f"(Found relevant info: {relevant_fact.strip()})")

    # AUGMENTATION STEP
    # We "wrap" the fact around the user's question
    prompt = f"""
    You are a professional Medical Doctor. 
    Use the following FACT to answer the patient's question. 
    If the fact isn't related, tell them to see a specialist.

    FACT: {relevant_fact}
    PATIENT QUESTION: {user_q}
    """

    # GENERATION STEP
    chat_completion = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model="llama-3.3-70b-versatile",
    )

    print(f"\nDoctor: {chat_completion.choices[0].message.content}")

if __name__ == "__main__":
    main()