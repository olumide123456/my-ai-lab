import chromadb
from sentence_transformers import SentenceTransformer

# 1. Initialize the Embedding Model
model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. Setup ChromaDB to save to a local folder called "my_vectordb"
client = chromadb.PersistentClient(path="./my_vectordb")

# 3. Create a "Collection" (This is like a table in a database)
# If it already exists, we just get it.
collection = client.get_or_create_collection(name="medical_knowledge")

# 4. Load your facts
with open("medical_facts.txt", "r") as f:
    facts = [line.strip() for line in f.readlines() if line.strip()]

# 5. Add them to the Database
print("--- 📥 ADDING FACTS TO CHROMADB ---")

for i, text in enumerate(facts):
    # Generate the math vector
    vector = model.encode(text).tolist()
    
    # Add to database with a unique ID
    collection.add(
        ids=[f"fact_{i}"],
        embeddings=[vector],
        documents=[text]
    )

print(f"Successfully stored {len(facts)} facts in './my_vectordb'")