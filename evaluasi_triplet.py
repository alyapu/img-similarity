import numpy as np
import random
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
import tensorflow as tf
from preprocess_triplet import get_datasets

# === 1. Set random seed global biar hasil selalu sama ===
SEED = 42
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)

# (Opsional tapi disarankan — biar GPU juga deterministik)
tf.config.experimental.enable_op_determinism()

# === Load embedder model ===
embedder = tf.keras.models.load_model(
    "embedder_triplet(5).keras",
    compile=False
)

# === fungsi untuk hitung embedding + distance ===
def get_embeddings(embedder, dataset):
    emb1, emb2, labels = [], [], []
    for batch in dataset:
        # batch[0] = dictionary {"anchor": a, "positive": p, "negative": n}
        batch_dict = batch[0]  
        anchor = batch_dict["anchor"]
        positive = batch_dict["positive"]
        negative = batch_dict["negative"]

        # hitung embedding
        emb_a = embedder.predict(anchor, verbose=0)
        emb_p = embedder.predict(positive, verbose=0)
        emb_n = embedder.predict(negative, verbose=0)

        # anchor vs positive → label 1
        emb1.append(emb_a)
        emb2.append(emb_p)
        labels.append(np.ones(len(emb_a)))

        # anchor vs negative → label 0
        emb1.append(emb_a)
        emb2.append(emb_n)
        labels.append(np.zeros(len(emb_a)))

    emb1 = np.concatenate(emb1)
    emb2 = np.concatenate(emb2)
    labels = np.concatenate(labels)
    return emb1, emb2, labels

def cosine_similarity(a, b):
    dot = np.sum(a * b, axis=1)
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return dot / norm

# === ambil data val & test ===
train_dataset, val_dataset, test_dataset = get_datasets()

# === ambil embeddings ===
val_emb1, val_emb2, val_labels = get_embeddings(embedder, val_dataset)
test_emb1, test_emb2, test_labels = get_embeddings(embedder, test_dataset)

# === pakai Cosine similarity ===
val_sim = cosine_similarity(val_emb1, val_emb2)
test_sim = cosine_similarity(test_emb1, test_emb2)

# === Cari threshold optimal di val ===
best_thr, best_f1 = None, -1
for thr in np.linspace(val_sim.min(), val_sim.max(), 300):
    preds = (val_sim >= thr).astype(int)   # similarity besar = mirip
    f1 = f1_score(val_labels, preds, zero_division=0)
    if f1 > best_f1:
        best_f1 = f1
        best_thr = thr

print("Best cosine threshold:", best_thr, "best f1 (val):", best_f1)

# === Evaluasi di test pakai threshold tsb ===
test_preds = (test_sim >= best_thr).astype(int)

metrics = {
    "f1": f1_score(test_labels, test_preds, zero_division=0),
    "accuracy": accuracy_score(test_labels, test_preds),
    "precision": precision_score(test_labels, test_preds, zero_division=0),
    "recall": recall_score(test_labels, test_preds, zero_division=0),
}

print("Test metrics:", metrics)

