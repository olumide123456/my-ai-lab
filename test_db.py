import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')
client = chromadb.PersistentClient(path="./my_vectordb")
collection = client.get_collection(name="medical_knowledge")

query = input("Ask the Database a medical question: ")
query_vec = model.encode(query).tolist()

# The "Query" command: find the 1 most similar result
results = collection.query(
    query_embeddings=[query_vec],
    n_results=1
)

print(f"\nResult from Database: {results['documents'][0][0]}")