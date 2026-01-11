import faiss
import numpy as np
import os
from utils import image_to_embedding, save_embeddings

def build_index(image_dir, index_path, embeddings_path):
    """
    Build FAISS index from images in directory.
    """
    # Get all image files
    image_paths = [os.path.join(image_dir, f) for f in os.listdir(image_dir) 
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    print(f"Found {len(image_paths)} images")
    
    # Extract embeddings
    embeddings = []
    valid_paths = []
    
    for i, img_path in enumerate(image_paths):
        print(f"Processing image {i+1}/{len(image_paths)}: {os.path.basename(img_path)}")
        emb = image_to_embedding(img_path)
        if emb is not None:
            embeddings.append(emb)
            valid_paths.append(img_path)
    
    embeddings = np.array(embeddings).astype('float32')
    
    # Normalize embeddings for cosine similarity
    faiss.normalize_L2(embeddings)
    
    # Build FAISS index (Inner Product for cosine similarity)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    
    # Save index and metadata
    faiss.write_index(index, index_path)
    save_embeddings(embeddings, valid_paths, embeddings_path)
    
    print(f"Index built: {index.ntotal} vectors, dimension {dimension}")
    print(f"Saved index: {index_path}")
    print(f"Saved metadata: {embeddings_path}")
    
    return index, valid_paths

if __name__ == "__main__":
    image_dir = "mediaeval-project/data/images"
    index_path = "../results/retrieval/index.faiss"
    embeddings_path = "../results/retrieval/embeddings.npz"
    
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    build_index(image_dir, index_path, embeddings_path)
