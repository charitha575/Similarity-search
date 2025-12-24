import os
import torch
import numpy as np
from PIL import Image
from transformers import ViTImageProcessor, ViTModel

DATASET_DIR = "data/processed/all"
EMBEDDINGS_PATH = "models/vit_embeddings.npy"
FILENAMES_PATH = "models/image_filenames.npy"

# Load ViT
processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
model = ViTModel.from_pretrained("google/vit-base-patch16-224")
model.eval()

embeddings = []
filenames = []


def extract_embedding(img_path):
    image = Image.open(img_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    # CLS token embedding
    return outputs.last_hidden_state[:, 0, :].squeeze().numpy()


def process_dataset():
    for file in os.listdir(DATASET_DIR):
        if file.lower().endswith((".jpg", ".png")):
            path = os.path.join(DATASET_DIR, file)

            try:
                emb = extract_embedding(path)
                embeddings.append(emb)
                filenames.append(file)
            except:
                continue


if __name__ == "__main__":
    process_dataset()

    os.makedirs("models", exist_ok=True)

    np.save(EMBEDDINGS_PATH, np.array(embeddings))
    np.save(FILENAMES_PATH, np.array(filenames))

    print("Embeddings shape:", np.array(embeddings).shape)
