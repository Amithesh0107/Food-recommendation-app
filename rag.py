from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Load your text chunks
with open("food_chunks.txt", "r", encoding="utf-8") as f:
    chunks = f.read().strip().split("\n\n")

# Initialize embedding model (this is a lightweight one)
model = SentenceTransformer('all-MiniLM-L6-v2')

# Convert chunks to embeddings
embeddings = model.encode(chunks, show_progress_bar=True)

# Convert to numpy float32 array
embedding_matrix = np.array(embeddings).astype("float32")

# Build FAISS index
index = faiss.IndexFlatL2(embedding_matrix.shape[1])
index.add(embedding_matrix)

# Save FAISS index and chunks for retrieval
faiss.write_index(index, "food_faiss.index")
with open("food_chunks_mapping.txt", "w", encoding="utf-8") as f:
    for chunk in chunks:
        f.write(chunk + "\n\n")

print("✅ FAISS index and chunk mapping saved.")
