import os
import cv2

RAW_DATA_DIR = "data/datasets/train_images"
PROCESSED_DIR = "data/processed/all"

IMAGE_SIZE = (224, 224)
MAX_IMAGES = 2000


def preprocess_images():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    count = 0

    for file in os.listdir(RAW_DATA_DIR):
        if count >= MAX_IMAGES:
            break

        if file.lower().endswith((".jpg", ".png")):
            img_path = os.path.join(RAW_DATA_DIR, file)
            img = cv2.imread(img_path)

            if img is None:
                continue

            img = cv2.resize(img, IMAGE_SIZE)
            cv2.imwrite(os.path.join(PROCESSED_DIR, file), img)
            count += 1

    print(f"Saved {count} images")


if __name__ == "__main__":
    preprocess_images()
