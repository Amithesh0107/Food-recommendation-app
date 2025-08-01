import streamlit as st
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import subprocess

# Load model and index
@st.cache_resource
def load_model_and_index():
    model = SentenceTransformer('all-MiniLM-L6-v2')
    index = faiss.read_index("food_faiss.index")
    return model, index

model, index = load_model_and_index()

# Load chunks
with open("food_chunks_mapping.txt", "r", encoding="utf-8") as f:
    chunks = f.read().strip().split("\n\n")

def get_top_chunks(query, top_k=5):
    query_vector = model.encode([query]).astype("float32")
    distances, indices = index.search(query_vector, top_k)
    return [chunks[i] for i in indices[0]]

def ask_mistral(prompt):
    cmd = ['ollama', 'run', 'mistral']
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    output, error = process.communicate(prompt)
    return output.strip()

# ---- Streamlit App ----
st.title("🍽️ Smart Food Recommendation (RAG + Mistral)")

query = st.text_input("Ask a food-related question", placeholder="e.g., Suggest dinner for South Indian diabetic")

if st.button("Get Recommendation") and query:
    with st.spinner("Thinking..."):
        top_chunks = get_top_chunks(query)
        context = "\n\n".join(top_chunks)
        final_prompt = f"Use the information below to answer the question:\n\n{context}\n\nQuestion: {query}\nAnswer:"
        response = ask_mistral(final_prompt)

    st.markdown("### 🤖 Mistral's Answer")
    st.write(response)
