import tensorflow as tf
from tensorflow.keras import layers, models, applications
from preprocess_triplet import get_datasets

# === 1. Backbone ===
def build_backbone(img_size=(224, 224, 3)):
    base_model = applications.MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=img_size
    )

    # freeze sebagian besar layer
    for layer in base_model.layers:
        layer.trainable = False  

    for layer in base_model.layers[-20:]:
        layer.trainable = True   

    return base_model

# === 2. Embedder (feature extractor) ===
def build_embedder(backbone):
    inputs = layers.Input(shape=(224, 224, 3))
    x = backbone(inputs)

    avg_pool = layers.GlobalAveragePooling2D()(x)
    max_pool = layers.GlobalMaxPooling2D()(x)
    x = layers.Concatenate()([avg_pool, max_pool])

    x = layers.Dense(512, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Dense(256, activation="relu")(x)
    x = tf.nn.l2_normalize(x, axis=1)   # normalize biar stabil

    return models.Model(inputs, x, name="Embedder")

# === 3. Triplet Network ===
def build_triplet(embedder):
    anchor_in   = layers.Input(shape=(224, 224, 3), name="anchor")
    positive_in = layers.Input(shape=(224, 224, 3), name="positive")
    negative_in = layers.Input(shape=(224, 224, 3), name="negative")

    emb_a = embedder(anchor_in)
    emb_p = embedder(positive_in)
    emb_n = embedder(negative_in)

    # gabungkan dalam satu tensor
    stacked = tf.stack([emb_a, emb_p, emb_n], axis=1)  # shape: (batch, 3, 256)

    return models.Model(
        inputs=[anchor_in, positive_in, negative_in],
        outputs=stacked,
        name="TripletModel"
    )

# === 4. Triplet Loss ===
def triplet_loss(margin=0.5):
    def loss(y_true, y_pred):
        emb_a, emb_p, emb_n = tf.unstack(y_pred, num=3, axis=1)

        pos_dist = tf.reduce_sum(tf.square(emb_a - emb_p), axis=1)
        neg_dist = tf.reduce_sum(tf.square(emb_a - emb_n), axis=1)

        losses = tf.maximum(pos_dist - neg_dist + margin, 0.0)
        return tf.reduce_mean(losses)
    return loss

# === 5. Load datasets ===
train_data, val_data, test_data = get_datasets(batch_size=32)

# === 6. Build model ===
backbone = build_backbone()
embedder = build_embedder(backbone)
triplet_model = build_triplet(embedder)

# kita compile dengan custom training step
triplet_model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss=triplet_loss(margin=0.5)
)

# === 7. Training ===
checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
    "triplet_best(4).keras",
    save_best_only=True,
    monitor="val_loss",
    mode="min"
)
earlystop_cb = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

history = triplet_model.fit(
    train_data,
    validation_data=val_data,
    epochs=30,
    callbacks=[checkpoint_cb, earlystop_cb]
)

# === 8. Save model ===
triplet_model.save("triplet_model(5).keras")
embedder.save("embedder_triplet(5).keras")
