import pandas as pd
from src.generation.utils import build_prompt
from src.retrieval.retrieval import retrieve_top_k
import os
# Load your dataset
df = pd.read_csv("data/captions/newsarticles.csv")

# Paths to your index
index_path = "results/retrieval/index.faiss"
embeddings_path = "results/retrieval/embeddings.npz"

# Retrieve for first 5 articles
for idx, row in df.head(5).iterrows():
    query = build_prompt(row['article_title'], row['article_tags'])
    print(f"\nArticle {row['article_id']}: {row['article_title'][:50]}...")
    
    results = retrieve_top_k(query, index_path, embeddings_path, k=3)
    for path, score in results:
        print(f"  Top match: {os.path.basename(path)} (score: {score:.3f})")
