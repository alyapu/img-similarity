import os
import itertools
import random
import pandas as pd
from glob import glob

data_dir = "data_merge"  # folder utama dataset kamu
folders = [f for f in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, f))]

triplets = []

for folder in folders:
    images = glob(os.path.join(data_dir, folder, "*.jpg"))
    
    # semua kombinasi anchor-positive dari folder ini
    for anchor, positive in itertools.combinations(images, 2):
        # pilih folder lain sebagai sumber negative
        negative_folder = random.choice([f for f in folders if f != folder])
        negative_images = glob(os.path.join(data_dir, negative_folder, "*.jpg"))
        negative = random.choice(negative_images)
        
        triplets.append([anchor, positive, negative])

print(f"Total triplets: {len(triplets)}")

# Simpan ke CSV
df = pd.DataFrame(triplets, columns=["anchor", "positive", "negative"])
df.to_csv("triplets_dataset.csv", index=False)

print("Sample data:")
print(df.head())
