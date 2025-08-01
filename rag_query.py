from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import subprocess

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Load FAISS index
index = faiss.read_index("food_faiss.index")

# Load text chunks
with open("food_chunks_mapping.txt", "r", encoding="utf-8") as f:
    chunks = f.read().strip().split("\n\n")

def get_top_chunks(query, top_k=5):
    # Convert query to embedding
    query_vector = model.encode([query]).astype("float32")
    
    # Search FAISS index
    distances, indices = index.search(query_vector, top_k)
    
    # Get top matching chunks
    return [chunks[i] for i in indices[0]]

def ask_mistral(prompt):
    # Use subprocess to run Ollama (ensure ollama is running)
    cmd = ['ollama', 'run', 'mistral']
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8')
    
    output, error = process.communicate(prompt)
    return output.strip()

# ---- MAIN INTERFACE ----
if __name__ == "__main__":
    user_query = input("Ask something about food recommendations: ")
    
    top_chunks = get_top_chunks(user_query)
    
    context = "\n\n".join(top_chunks)
    
    final_prompt = f"Use the information below to answer the question:\n\n{context}\n\nQuestion: {user_query}\nAnswer:"
    
    response = ask_mistral(final_prompt)
    print("\n🤖 Mistral's Answer:\n", response)
