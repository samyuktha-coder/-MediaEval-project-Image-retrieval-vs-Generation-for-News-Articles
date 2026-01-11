import pandas as pd
import os
import sys
import numpy as np
import faiss
from PIL import Image
from sentence_transformers import SentenceTransformer
import shutil

# Add retrieval utils to path and load model
sys.path.append('src/retrieval')
from src.generation.utils import build_prompt

# Load CLIP model directly
device = "cuda" if 'cuda' in str(next((x for x in os.sys.modules.keys() if 'torch' in x.lower()), '')) else "cpu"
model = SentenceTransformer('clip-ViT-B-32', device=device)

def text_to_embedding(text):
    return model.encode([text])[0]

def retrieve_top_k(query, index_path, embeddings_path, k=1):
    index = faiss.read_index(index_path)
    metadata = np.load(embeddings_path, allow_pickle=True)
    image_paths = metadata['paths']
    
    query_emb = text_to_embedding(query).reshape(1, -1).astype('float32')
    faiss.normalize_L2(query_emb)
    scores, indices = index.search(query_emb, k)
    
    results = []
    for i, idx in enumerate(indices[0]):
        if idx < len(image_paths):
            results.append((image_paths[idx], float(scores[0][i])))
    return sorted(results, key=lambda x: x[1], reverse=True)

# MAIN PIPELINE
if __name__ == "__main__":
    df = pd.read_csv("mediaeval-project\\data\\captions\\newsarticles.csv")
    index_path = "results/retrieval/index.faiss"
    embeddings_path = "results/retrieval/embeddings.npz"
    output_dir = "results/retrieval_results"
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("🚀 Processing articles...")
    for idx, row in df.iterrows():
        article_id = str(row['article_id'])
        query = build_prompt(row['article_title'], row['article_tags'])
        
        results = retrieve_top_k(query, index_path, embeddings_path, k=3)
        
        if results:
            top_image = results[0][0]
            output_path = os.path.join(output_dir, f"{article_id}.png")
            shutil.copy2(top_image, output_path)
            print(f"✅ {article_id}: {os.path.basename(top_image)} (score: {results[0][1]:.3f})")
        else:
            print(f"❌ No results for {article_id}")
    
    print(f"\n🎉 COMPLETE! Results saved to {output_dir}/")
