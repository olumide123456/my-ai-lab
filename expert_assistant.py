import os
import chromadb
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

# 1. Load Environment Variables
load_dotenv()

def main():
    # 2. Setup the Tools (LLM and Math Model)
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    embed_model = SentenceTransformer('all-MiniLM-L6-v2')

    # 3. Initialize the Database Client (THIS DEFINES db_client)
    db_client = chromadb.PersistentClient(path="./my_vectordb")
    
    # 4. Connect to the Collection
    try:
        collection = db_client.get_collection(name="pdf_with_sources")
    except Exception:
        print("Error: Collection 'pdf_with_sources' not found. Did you run ingest_pdf.py first?")
        return

    print("--- 🖨️ 3D PRINTING EXPERT (WITH SOURCES) ONLINE ---")
    
    while True:
        user_query = input("\nAsk about 3D Printing (or 'quit'): ")
        
        if user_query.lower() == 'quit':
            break

        # A. RETRIEVAL (Get text + Metadata)
        query_vec = embed_model.encode([user_query])[0].tolist()
        results = collection.query(
            query_embeddings=[query_vec],
            n_results=2 
        )
        
        # Prepare the context and the page numbers
        context = "\n\n".join(results['documents'][0])
        sources = [str(m['page']) for m in results['metadatas'][0]]

        # B. AUGMENTATION (The Prompt)
        prompt = f"""
        You are a 3D Printing Expert. Use the provided context to answer.
        Be technical and precise. 
        
        CONTEXT:
        {context}

        QUESTION: {user_query}
        """

        # C. GENERATION (The Streaming Response)
        completion = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.3-70b-versatile",
            stream=True
        )

        print("\nExpert Response: ", end="", flush=True)
        for chunk in completion:
            if chunk.choices[0].delta.content:
                print(chunk.choices[0].delta.content, end="", flush=True)
        
        # D. THE CITATION BOX
        print(f"\n\n📚 SOURCES USED: Page(s) {', '.join(sources)}")
        print("-" * 30)

if __name__ == "__main__":
    main()