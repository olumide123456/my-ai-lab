import os
import streamlit as st
import chromadb
from pypdf import PdfReader
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

# 1. SETUP & TOOLS
st.set_page_config(page_title="Universal AI Assistant", page_icon="📑")
load_dotenv()

@st.cache_resource
def load_tools():
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    db_client = chromadb.PersistentClient(path="./my_vectordb")
    # We'll use a new collection for uploaded files
    collection = db_client.get_or_create_collection(name="user_uploads")
    return client, embed_model, collection

client, embed_model, collection = load_tools()

# 2. THE SIDEBAR (File Uploader)
with st.sidebar:
    st.header("📂 Upload Knowledge")
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")
    
    if uploaded_file:
        if st.button("Process & Index PDF"):
            with st.spinner("Reading and Indexing..."):
                reader = PdfReader(uploaded_file)
                for i, page in enumerate(reader.pages):
                    text = page.extract_text()
                    if text and len(text) > 50:
                        vector = embed_model.encode(text).tolist()
                        collection.add(
                            ids=[f"{uploaded_file.name}_{i}"],
                            embeddings=[vector],
                            documents=[text],
                            metadatas=[{"source": uploaded_file.name, "page": i + 1}]
                        )
            st.success(f"Successfully indexed {len(reader.pages)} pages!")

# 3. CHAT INTERFACE
st.title("📑 Universal PDF Expert")
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if user_prompt := st.chat_input("Ask a question about your uploaded document..."):
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        # A. SEARCH (Look at the user_uploads collection)
        query_vec = embed_model.encode([user_prompt])[0].tolist()
        results = collection.query(query_embeddings=[query_vec], n_results=1)
        
        if results['documents'] and results['documents'][0]:
            context = results['documents'][0][0]
            page = results['metadatas'][0][0]['page']

            # B. STREAM
            placeholder = st.empty()
            full_response = ""
            
            completion = client.chat.completions.create(
                messages=[{"role": "user", "content": f"Context: {context}\n\nQuestion: {user_prompt}"}],
                model="llama-3.3-70b-versatile",
                stream=True 
            )

            for chunk in completion:
                if chunk.choices[0].delta.content:
                    full_response += chunk.choices[0].delta.content
                    placeholder.markdown(full_response + "▌")
            
            placeholder.markdown(f"{full_response}\n\n**Sources: Page {page}**")
            st.session_state.messages.append({"role": "assistant", "content": full_response})
        else:
            st.warning("Please upload and process a PDF in the sidebar first!")