import os

RAW_DATA_DIR = "data/raw/deepfashion"

for root, dirs, files in os.walk(RAW_DATA_DIR):
    print("ROOT:", root)
    print("DIRS:", dirs)
    print("FILES:", files[:10])
    break
