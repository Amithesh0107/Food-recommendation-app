from sentence_transformers import SentenceTransformer
import faiss
import pickle

# Load your text chunks
with open("food_chunks.txt", "r", encoding="utf-8") as f:
    chunks = f.readlines()

# Save chunks for later retrieval
with open("food_chunks_mapping.txt", "w", encoding="utf-8") as f:
    f.writelines(chunks)

# Embed
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(chunks, convert_to_tensor=False)

# Build FAISS index
dim = len(embeddings[0])
index = faiss.IndexFlatL2(dim)
index.add(embeddings)

faiss.write_index(index, "food_faiss.index")
