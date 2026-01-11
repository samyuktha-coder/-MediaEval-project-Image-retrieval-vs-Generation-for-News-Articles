import torch
from sentence_transformers import SentenceTransformer
from PIL import Image
import numpy as np
import os

# Load CLIP model (modern, no version conflicts)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer('clip-ViT-B-32', device=device)

def text_to_embedding(text):
    """Convert text query (article title + tags) to CLIP embedding."""
    embedding = model.encode([text])
    return embedding[0]

def image_to_embedding(image_path):
    """Convert image to CLIP embedding."""
    try:
        image = Image.open(image_path).convert('RGB')
        embedding = model.encode(image)
        return embedding
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None

def save_embeddings(embeddings, paths, output_path):
    """Save embeddings and paths for later use."""
    np.savez_compressed(output_path, embeddings=embeddings, paths=paths)
    print(f"Saved embeddings to {output_path}")
