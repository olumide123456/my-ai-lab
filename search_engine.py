from sentence_transformers import SentenceTransformer
import numpy as np
import os

# 1. Load the "Math Brain"
model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. Load the facts from our text file
with open("medical_facts.txt", "r") as f:
    facts = f.readlines()

# 3. Turn all the facts into Vectors (this is called "Indexing")
print("--- 📚 INDEXING KNOWLEDGE BASE ---")
fact_embeddings = model.encode(facts)

def get_best_fact(query):
    # Turn the user's question into math
    query_embedding = model.encode([query])
    
    # Compare the question to EVERY fact in our library
    similarities = [
        np.dot(query_embedding[0], f_emb) / (np.linalg.norm(query_embedding[0]) * np.linalg.norm(f_emb))
        for f_emb in fact_embeddings
    ]
    
    # Find the index of the highest similarity score
    best_index = np.argmax(similarities)
    return facts[best_index], similarities[best_index]

# 4. Test the search
user_q = input("\nWhat is your symptom? ")
found_fact, score = get_best_fact(user_q)

print(f"\n--- 🧪 SEARCH RESULT (Score: {score:.4f}) ---")
print(f"Most Relevant Fact: {found_fact}")