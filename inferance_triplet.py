import numpy as np
import tensorflow as tf
from preprocess_triplet import preprocess_image

# === 1. Load embedder model ===
embedder = tf.keras.models.load_model("embedder_triplet(5).keras", compile=False)

# === 2. Set threshold (hasil terbaik dari evaluasi) ===
BEST_THRESHOLD = 0.5125   # ganti sesuai hasil validasi kamu

# === 3. Fungsi hitung cosine similarity ===
def cosine_similarity(emb1, emb2):
    dot = np.sum(emb1 * emb2, axis=1)
    norm = np.linalg.norm(emb1, axis=1) * np.linalg.norm(emb2, axis=1)
    return dot / norm

# === 4. Fungsi cek kemiripan 2 gambar ===
def predict_similarity(img1_path, img2_path, embedder, threshold=BEST_THRESHOLD):
    # Preprocess gambar (resize, normalize, tanpa augment)
    img1 = preprocess_image(img1_path, augment=False)[None, ...]
    img2 = preprocess_image(img2_path, augment=False)[None, ...]

    # Embedding
    emb1 = embedder.predict(img1, verbose=0)
    emb2 = embedder.predict(img2, verbose=0)

    # Cosine similarity
    cos_sim = cosine_similarity(emb1, emb2)

    # Tentukan mirip/tidak
    is_similar = cos_sim >= threshold
    similarity_score = np.clip(cos_sim * 100, 0, 100)

    return bool(is_similar[0]), similarity_score[0], cos_sim[0]

# === 5. Contoh penggunaan ===
if __name__ == "__main__":
    img_a = "data_merge/rumah195/img_713.jpg"
    img_b = "data_merge/rumah195/img_714.jpg"

    is_similar, score, cos_sim = predict_similarity(img_a, img_b, embedder)
    print(f"Mirip: {is_similar}, Skor: {score:.2f}%, Cosine similarity: {cos_sim:.4f}")
