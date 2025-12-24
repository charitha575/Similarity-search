import os
import numpy as np
import torch
from PIL import Image
from transformers import ViTImageProcessor, ViTModel
from sklearn.metrics.pairwise import cosine_similarity

EMBEDDINGS_PATH = "models/vit_embeddings.npy"
FILENAMES_PATH = "models/image_filenames.npy"
DATASET_DIR = "data/processed/all"

# Load embeddings
embeddings = np.load(EMBEDDINGS_PATH)
filenames = np.load(FILENAMES_PATH)

# Load ViT
processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
model = ViTModel.from_pretrained("google/vit-base-patch16-224")
model.eval()


def extract_embedding(image_path):
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    return outputs.last_hidden_state[:, 0, :].squeeze().numpy()


def find_similar_images(query_image_path, top_k=5):
    query_embedding = extract_embedding(query_image_path).reshape(1, -1)

    similarities = cosine_similarity(query_embedding, embeddings)[0]
    top_indices = similarities.argsort()[-top_k:][::-1]

    results = []
    for idx in top_indices:
        results.append({
            "image": os.path.join(DATASET_DIR, filenames[idx]),
            "score": similarities[idx]
        })

    return results


if __name__ == "__main__":
    query_image = "data/query/user_upload.webp"  # ✅ RELATIVE PATH
    results = find_similar_images(query_image)

    for res in results:
        print(res["image"], "-> Similarity:", res["score"])
