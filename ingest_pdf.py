import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')
client = chromadb.PersistentClient(path="./my_vectordb")
# We will use a NEW collection to avoid mixing data
collection = client.get_or_create_collection(name="pdf_with_sources")

def ingest_pdf(file_path):
    reader = PdfReader(file_path)
    print(f"--- 📖 INDEXING {len(reader.pages)} PAGES WITH SOURCES ---")

    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and len(text) > 50: # Skip empty pages
            vector = model.encode(text).tolist()
            
            # THE UPGRADE: We add 'metadatas' here
            collection.add(
                ids=[f"page_{i}"],
                embeddings=[vector],
                documents=[text],
                metadatas=[{"source": file_path, "page": i + 1}]
            )
        
        if i % 20 == 0:
            print(f"Processed page {i}...")

    print("\n✅ SUCCESS: Indexed with Page Metadata!")

if __name__ == "__main__":
    ingest_pdf("knowledge.pdf")