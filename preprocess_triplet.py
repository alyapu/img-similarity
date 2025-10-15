import os
import random
import numpy as np
import pandas as pd
from glob import glob
from sklearn.model_selection import train_test_split
import tensorflow as tf

# Set global seed
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Data augmentation layer dengan seed
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal", seed=SEED),
    tf.keras.layers.RandomRotation(0.05, seed=SEED),   # lebih kecil supaya tidak terlalu ekstrim
    tf.keras.layers.RandomZoom(0.1, seed=SEED),
    tf.keras.layers.RandomTranslation(0.05, 0.05, seed=SEED),  # lebih natural, ±5%
    tf.keras.layers.RandomBrightness(0.4, seed=SEED),   # lebih bervariasi
    tf.keras.layers.RandomContrast(0.2, seed=SEED)
], name="data_augmentation")


def preprocess_image(img_path, img_size=(224,224), augment=False):
    img = tf.keras.utils.load_img(img_path, target_size=img_size)
    img = tf.keras.utils.img_to_array(img)
 
    if augment: 
        img = data_augmentation(tf.expand_dims(img, axis=0)) 
        img = tf.squeeze(img, axis=0)

    img = img / 255.0
    return img

def preprocess_triplet(a_path, p_path, n_path, img_size=(224,224)):
    return (preprocess_image(a_path, img_size, augment=True),   # augment
            preprocess_image(p_path, img_size, augment=True),   # augment
            preprocess_image(n_path, img_size, augment=True))  # tanpa augment


# === 2. Load dataset ===

df = pd.read_csv("triplets_dataset.csv")  


# === 3. Split dataset (tanpa stratify) ===
train_df, temp_df = train_test_split(df, test_size=0.3, random_state=42, shuffle=True)
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, shuffle=True)

print("Train:", len(train_df), "Val:", len(val_df), "Test:", len(test_df))

# === 4. Contoh preprocess ===
a, p, n = preprocess_triplet(train_df.iloc[0]["anchor"],
                             train_df.iloc[0]["positive"],
                             train_df.iloc[0]["negative"])
print(a.shape, p.shape, n.shape)

# === 5. Bikin tf.data.Dataset dari DataFrame ===
def make_dataset(df, batch_size=32, shuffle=True):
    anchors = df["anchor"].values
    positives = df["positive"].values
    negatives = df["negative"].values

    dataset = tf.data.Dataset.from_tensor_slices((anchors, positives, negatives))

    def load_triplet(a_path, p_path, n_path):
        a, p, n = preprocess_triplet(a_path.numpy().decode(),
                                     p_path.numpy().decode(),
                                     n_path.numpy().decode())
        return a, p, n

    def tf_wrapper(a, p, n):
        a, p, n = tf.py_function(load_triplet, [a, p, n],
                                [tf.float32, tf.float32, tf.float32])
        a.set_shape((224,224,3))
        p.set_shape((224,224,3))
        n.set_shape((224,224,3))
        
        # kembalikan tuple ((anchor, positive, negative), dummy_label)
        return ({"anchor": a, "positive": p, "negative": n}, tf.zeros((1,)))

    dataset = dataset.map(tf_wrapper, num_parallel_calls=tf.data.AUTOTUNE)

    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(df), seed=SEED, reshuffle_each_iteration=False)

    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset

#=== Fungsi utama untuk dipanggil di train.py ===
def get_datasets(csv_path="triplets_dataset.csv", batch_size=32):
    df = pd.read_csv(csv_path)

    # sort biar urutan selalu sama
    df = df.sort_values(by=["anchor", "positive", "negative"]).reset_index(drop=True)

    # split
    train_df, temp_df = train_test_split(df, test_size=0.3, random_state=SEED, shuffle=True)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=SEED, shuffle=True)

    print("Train:", len(train_df), "Val:", len(val_df), "Test:", len(test_df))

    train_data = make_dataset(train_df, batch_size=batch_size, shuffle=True)
    val_data   = make_dataset(val_df, batch_size=batch_size, shuffle=False)
    test_data  = make_dataset(test_df, batch_size=batch_size, shuffle=False)

    return train_data, val_data, test_data
