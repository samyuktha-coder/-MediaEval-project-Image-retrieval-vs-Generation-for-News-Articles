import faiss
import numpy as np
import os
import sys

# Add the retrieval directory to Python path
sys.path.insert(0, os.path.dirname(__file__))
from utils import text_to_embedding  # Now works!

def retrieve_top_k(query, index_path, embeddings_path, k=10):
    """Retrieve top-k images for a text query."""
    index = faiss.read_index(index_path)
    
    # Load image paths
    metadata = np.load(embeddings_path, allow_pickle=True)
    image_paths = metadata['paths']
    
    # Get query embedding
    query_emb = text_to_embedding(query).reshape(1, -1).astype('float32')
    faiss.normalize_L2(query_emb)
    
    # Search
    scores, indices = index.search(query_emb, k)
    
    results = []
    for i, idx in enumerate(indices[0]):
        if idx < len(image_paths):
            results.append((image_paths[idx], float(scores[0][i])))
    
    return sorted(results, key=lambda x: x[1], reverse=True)

if __name__ == "__main__":
    query = "red image"
    index_path = "../results/retrieval/index.faiss"
    embeddings_path = "../results/retrieval/embeddings.npz"
    
    results = retrieve_top_k(query, index_path, embeddings_path, k=5)
    print("🔍 Top similar images:")
    for path, score in results:
        print(f"  {score:.4f} - {os.path.basename(path)}")
