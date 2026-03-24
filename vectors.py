from sentence_transformers import SentenceTransformer
import numpy as np

# 1. Load a tiny, fast "Embedding Model"
# This downloads a small 'brain' that knows how to turn text into math
model = SentenceTransformer('all-MiniLM-L6-v2')

sentences = [
    "I have a sore throat",
    "My neck is painful",
    "The weather is sunny today"
]

# 2. Turn sentences into numbers (Vectors)
embeddings = model.encode(sentences)

# 3. Logic to compare the numbers (Cosine Similarity)
def similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

print("\n--- 🧠 AI SEMANTIC SEARCH TEST ---")
# Compare "Throat" (0) with "Neck" (1)
score_medical = similarity(embeddings[0], embeddings[1])
# Compare "Throat" (0) with "Weather" (2)
score_random = similarity(embeddings[0], embeddings[2])

print(f"Similarity (Sore Throat vs Painful Neck): {score_medical:.4f}")
print(f"Similarity (Sore Throat vs Sunny Weather): {score_random:.4f}")

if score_medical > score_random:
    print("\nResult: The AI correctly sees that throat and neck issues are related!")