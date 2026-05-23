"""
STEP 2 — ArcFace Training (Optimized)
======================================
Optimizations:
1. Mixed Precision (float16) — 2x faster on T4 GPU
2. XLA JIT compilation — graph optimize
3. Larger batch size (128) — better GPU utilization
4. tf.data cache + prefetch — no disk bottleneck
5. Paths updated for Colab Notebooks folder

Run on Colab:
  !python step2_train_arcface.py
"""

import os
import math
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

# ── Mixed Precision: float16 on GPU, float32 where needed ────────────────────
tf.keras.mixed_precision.set_global_policy("mixed_float16")

# ── Config ───────────────────────────────────────────────────────────────────
ALIGNED_DIR     = "/kaggle/input/datasets/abhishek222137/aligned-faces-2000/aligned_faces"
EMBED_SAVE_PATH = "/kaggle/working/arcface_embedder.keras"

IMG_SIZE            = 112
BATCH_SIZE          = 256   # EfficientNetB3 zyada memory leta hai
EPOCHS              = 55    # 10 frozen + 45 finetune
EMBEDDING_DIM       = 512
ARC_MARGIN          = 0.5
ARC_SCALE           = 64.0
LR_INITIAL          = 1e-3
VAL_PAIRS           = 5000
MIN_IMGS_PER_PERSON = 2
STEPS_CKPT_PATH     = "/kaggle/working/arcface_steps_ckpt.weights.h5"
STEPS_LOG_PATH      = "/kaggle/working/arcface_steps_log.txt"
SAVE_EVERY_STEPS    = 50


# ── Drive mount ───────────────────────────────────────────────────────────────
def maybe_mount_drive():
    pass  # Kaggle pe Drive mount nahi hoti


# ── rclone Drive Sync Setup ───────────────────────────────────────────────────
DRIVE_SAVE_DIR = "gdrive:ArcFace_Checkpoints"   # Drive folder name

def setup_rclone(client_id, client_secret, token):
    """
    Ek baar run karo — rclone configure karta hai Drive ke saath.
    client_id, client_secret: Google Cloud Console se
    token: OAuth token JSON string
    """
    import subprocess, os
    os.makedirs('/root/.config/rclone', exist_ok=True)
    config = f"""[gdrive]
type = drive
client_id = {client_id}
client_secret = {client_secret}
token = {token}
"""
    with open('/root/.config/rclone/rclone.conf', 'w') as f:
        f.write(config)
    print("rclone configured!")

def sync_to_drive(local_path):
    """Local file → Drive pe copy karo."""
    import subprocess, shutil
    # rclone available nahi hai toh skip
    if not shutil.which('rclone'):
        return
    try:
        result = subprocess.run(
            ['rclone', 'copy', local_path, DRIVE_SAVE_DIR, '--progress'],
            capture_output=True, text=True, timeout=120
        )
        if result.returncode == 0:
            print(f"Drive sync done: {local_path}")
        else:
            print(f"Sync failed: {result.stderr}")
    except Exception as e:
        print(f"Sync error: {e}")


# ── Dataset index ─────────────────────────────────────────────────────────────
def build_dataset_index(aligned_dir, min_imgs=MIN_IMGS_PER_PERSON):
    person_dirs = sorted([
        d for d in os.listdir(aligned_dir)
        if os.path.isdir(os.path.join(aligned_dir, d))
    ])
    person_to_paths = {}
    label_to_name   = {}
    label = 0
    for person in person_dirs:
        person_dir = os.path.join(aligned_dir, person)
        imgs = [
            os.path.join(person_dir, f)
            for f in os.listdir(person_dir)
            if f.lower().endswith(".jpg")
        ]
        if len(imgs) < min_imgs:
            continue
        person_to_paths[label] = imgs
        label_to_name[label]   = person
        label += 1
    n_classes = label
    print(f"Classes: {n_classes}, Images: {sum(len(v) for v in person_to_paths.values())}")
    return person_to_paths, label_to_name, n_classes


# ── tf.data pipeline ──────────────────────────────────────────────────────────
def make_tf_dataset(person_to_paths, label_list, augment=True, batch_size=BATCH_SIZE):
    all_paths, all_labels = [], []
    for lbl in label_list:
        for p in person_to_paths[lbl]:
            all_paths.append(p)
            all_labels.append(lbl)

    all_paths  = tf.constant(all_paths)
    all_labels = tf.constant(all_labels, dtype=tf.int32)

    ds = tf.data.Dataset.from_tensor_slices((all_paths, all_labels))
    ds = ds.shuffle(buffer_size=len(all_paths), reshuffle_each_iteration=True)

    def load_and_preprocess(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
        img = tf.cast(img, tf.float32)
        img = (img / 127.5) - 1.0
        return img, label

    def augment_fn(img, label):
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_brightness(img, max_delta=0.3)
        img = tf.image.random_contrast(img, lower=0.7, upper=1.3)
        img = tf.image.random_saturation(img, lower=0.7, upper=1.3)
        img = tf.image.random_hue(img, max_delta=0.05)
        img = tf.image.resize_with_crop_or_pad(img, IMG_SIZE + 14, IMG_SIZE + 14)
        img = tf.image.random_crop(img, [IMG_SIZE, IMG_SIZE, 3])
        # Random grayscale (10% chance) — lighting variation
        if tf.random.uniform(()) < 0.10:
            img = tf.image.rgb_to_grayscale(img)
            img = tf.image.grayscale_to_rgb(img)
        img = tf.clip_by_value(img, -1.0, 1.0)
        return img, label

    ds = ds.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    if augment:
        ds = ds.map(augment_fn, num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(batch_size, drop_remainder=True)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


# ── ArcFace Layer (float32 explicitly for stability) ──────────────────────────
class ArcFaceLayer(layers.Layer):
    def __init__(self, n_classes, margin=0.5, scale=64.0, **kwargs):
        kwargs["dtype"] = "float32"   # mixed precision ke saath stability
        super().__init__(**kwargs)
        self.n_classes = n_classes
        self.margin    = margin
        self.scale     = scale
        self.cos_m     = math.cos(margin)
        self.sin_m     = math.sin(margin)
        self.th        = math.cos(math.pi - margin)
        self.mm        = math.sin(math.pi - margin) * margin

    def build(self, input_shape):
        embedding_dim = input_shape[0][-1]
        self.W = self.add_weight(
            name="arcface_weights",
            shape=(embedding_dim, self.n_classes),
            initializer="glorot_uniform",
            trainable=True,
            dtype="float32",
        )

    def call(self, inputs, training=None):
        embeddings, labels = inputs
        embeddings = tf.cast(embeddings, tf.float32)   # float16 → float32

        W_norm   = tf.math.l2_normalize(self.W, axis=0)
        emb_norm = tf.math.l2_normalize(embeddings, axis=1)
        cosine   = tf.clip_by_value(tf.matmul(emb_norm, W_norm), -1.0 + 1e-7, 1.0 - 1e-7)

        if not training:
            return cosine * self.scale

        sine    = tf.sqrt(tf.maximum(1.0 - tf.square(cosine), 1e-9))
        phi     = cosine * self.cos_m - sine * self.sin_m
        phi     = tf.where(cosine > self.th, phi, cosine - self.mm)
        one_hot = tf.one_hot(labels, depth=self.n_classes)
        logits  = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        return logits * self.scale

    def get_config(self):
        config = super().get_config()
        config.update({"n_classes": self.n_classes, "margin": self.margin, "scale": self.scale})
        return config


# ── L2 Normalize Layer (Lambda replace) ──────────────────────────────────────
class L2NormalizeLayer(layers.Layer):
    def call(self, x):
        return tf.math.l2_normalize(tf.cast(x, tf.float32), axis=1)
    def get_config(self):
        return super().get_config()


# ── Embedder ──────────────────────────────────────────────────────────────────
def build_embedder(input_shape=(IMG_SIZE, IMG_SIZE, 3), embedding_dim=EMBEDDING_DIM):
    backbone = tf.keras.applications.EfficientNetB3(
        include_top=False, weights="imagenet", input_shape=input_shape
    )
    backbone.trainable = False

    inp = layers.Input(shape=input_shape, name="face_input")
    x   = backbone(inp, training=False)
    x   = layers.GlobalAveragePooling2D()(x)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dense(embedding_dim, use_bias=False)(x)
    x   = layers.BatchNormalization()(x)
    x   = L2NormalizeLayer(name="embedding")(x)
    return models.Model(inp, x, name="Embedder")


def build_arcface_model(embedder, n_classes):
    img_input   = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image")
    label_input = layers.Input(shape=(), dtype=tf.int32, name="label")
    embedding   = embedder(img_input)
    logits      = ArcFaceLayer(n_classes=n_classes, margin=ARC_MARGIN,
                               scale=ARC_SCALE, name="arcface")(
                               [embedding, label_input], training=True)
    return models.Model(inputs=[img_input, label_input], outputs=logits, name="ArcFace_Model")


# ── Validation AUC ────────────────────────────────────────────────────────────
def compute_val_auc(embedder, person_to_paths, val_labels, n_pairs=VAL_PAIRS):
    print(f"\nVal AUC compute ({n_pairs} pairs)...")
    val_labels = list(val_labels)
    sims, attempts = [], 0

    while len(sims) < n_pairs and attempts < n_pairs * 20:
        attempts += 1
        is_same = np.random.randint(0, 2)
        if is_same:
            lbl  = np.random.choice(val_labels)
            imgs = person_to_paths.get(lbl, [])
            if len(imgs) < 2: continue
            p1, p2 = np.random.choice(imgs, 2, replace=False)
        else:
            if len(val_labels) < 2: continue
            l1, l2 = np.random.choice(val_labels, 2, replace=False)
            imgs1, imgs2 = person_to_paths.get(l1, []), person_to_paths.get(l2, [])
            if not imgs1 or not imgs2: continue
            p1, p2 = np.random.choice(imgs1), np.random.choice(imgs2)

        def load_img(path):
            img = tf.io.read_file(path)
            img = tf.image.decode_jpeg(img, channels=3)
            img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
            return ((tf.cast(img, tf.float32) / 127.5) - 1.0).numpy()

        try:
            sims.append((load_img(p1), load_img(p2), float(is_same)))
        except:
            continue

    if len(sims) < 100:
        print("Bahut kam val pairs. Check aligned_faces.")
        return 0.0

    x1 = np.array([s[0] for s in sims], dtype=np.float32)
    x2 = np.array([s[1] for s in sims], dtype=np.float32)
    y  = np.array([s[2] for s in sims], dtype=np.float32)

    e1 = embedder.predict(x1, batch_size=256, verbose=0)
    e2 = embedder.predict(x2, batch_size=256, verbose=0)
    cosine_sim = np.sum(e1 * e2, axis=1)
    auc = roc_auc_score(y, cosine_sim)

    thresholds = np.linspace(-1, 1, 2001)
    best_acc, best_thr = 0.0, 0.0
    for thr in thresholds:
        acc = np.mean((cosine_sim >= thr).astype(np.float32) == y)
        if acc > best_acc:
            best_acc, best_thr = acc, thr

    print(f"  Val AUC:        {auc:.4f}")
    print(f"  Best threshold: {best_thr:.4f}  accuracy: {best_acc:.4f}\n")
    return auc


# ── ArcFace Trainer with XLA ──────────────────────────────────────────────────
class ArcFaceTrainer(tf.keras.Model):
    def __init__(self, arcface_model, embedder, n_classes):
        super().__init__()
        self.arcface_model  = arcface_model
        self.embedder       = embedder
        self.n_classes      = n_classes

    def compile(self, optimizer, **kwargs):
        super().compile(**kwargs)
        self.opt          = optimizer
        self.loss_fn      = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        self.acc_metric   = tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")
        self.loss_tracker = tf.keras.metrics.Mean(name="loss")

    @property
    def metrics(self):
        return [self.loss_tracker, self.acc_metric]

    @tf.function(jit_compile=True)   # XLA
    def train_step(self, data):
        images, labels = data
        with tf.GradientTape() as tape:
            logits = self.arcface_model([images, labels], training=True)
            loss   = tf.cast(self.loss_fn(labels, logits), tf.float32)
        grads = tape.gradient(loss, self.arcface_model.trainable_variables)
        self.opt.apply_gradients(zip(grads, self.arcface_model.trainable_variables))
        self.loss_tracker.update_state(loss)
        self.acc_metric.update_state(labels, logits)
        return {m.name: m.result() for m in self.metrics}

    @tf.function(jit_compile=True)   # XLA
    def test_step(self, data):
        images, labels = data
        logits = self.arcface_model([images, labels], training=False)
        loss   = tf.cast(self.loss_fn(labels, logits), tf.float32)
        self.loss_tracker.update_state(loss)
        self.acc_metric.update_state(labels, logits)
        return {m.name: m.result() for m in self.metrics}


# ── Step-level Checkpoint Callback ───────────────────────────────────────────
class StepCheckpointCallback(tf.keras.callbacks.Callback):
    """Har SAVE_EVERY_STEPS steps pe weights save karo."""
    def __init__(self, arcface_model, save_every=SAVE_EVERY_STEPS,
                 ckpt_path=STEPS_CKPT_PATH, log_path=STEPS_LOG_PATH):
        super().__init__()
        self.arcface_model = arcface_model
        self.save_every    = save_every
        self.ckpt_path     = ckpt_path
        self.log_path      = log_path
        self.global_step   = 0

    def on_train_begin(self, logs=None):
        # Resume: saved step load karo
        if os.path.exists(self.log_path):
            with open(self.log_path) as f:
                self.global_step = int(f.read().strip())
            print(f"Step log mila: {self.global_step} steps already done")
        if os.path.exists(self.ckpt_path):
            self.arcface_model.load_weights(self.ckpt_path)
            print(f"Step checkpoint load hua: {self.ckpt_path}")

    def on_train_batch_end(self, batch, logs=None):
        self.global_step += 1
        if self.global_step % self.save_every == 0:
            self.arcface_model.save_weights(self.ckpt_path)
            with open(self.log_path, "w") as f:
                f.write(str(self.global_step))
            # Drive pe sync karo
            sync_to_drive(self.ckpt_path)
            sync_to_drive(self.log_path)



class ValAUCCallback(tf.keras.callbacks.Callback):
    def __init__(self, embedder, person_to_paths, val_labels,
                 n_pairs=VAL_PAIRS, save_path=EMBED_SAVE_PATH, patience=6):
        super().__init__()
        self.embedder        = embedder
        self.person_to_paths = person_to_paths
        self.val_labels      = val_labels
        self.n_pairs         = n_pairs
        self.save_path       = save_path
        self.patience        = patience
        self.best_auc        = -1.0
        self.wait            = 0

    def on_epoch_end(self, epoch, logs=None):
        loss = logs.get("loss", 0)
        acc  = logs.get("accuracy", 0)
        print(f"\n--- Epoch {epoch+1} Training Stats ---")
        print(f"  Loss:     {loss:.4f}  {'✅ decreasing' if loss < 35 else '⚠️ still high'}")
        print(f"  Accuracy: {acc:.4f}  {'✅ learning' if acc > 0.01 else '⚠️ not learning yet'}")

        auc  = compute_val_auc(self.embedder, self.person_to_paths,
                               self.val_labels, self.n_pairs)
        logs = logs or {}
        logs["val_cosine_auc"] = auc

        if auc > self.best_auc:
            self.best_auc = auc
            self.wait     = 0
            print(f"  ✅ Best AUC → {auc:.4f}. Saving embedder...")
            self.embedder.save(self.save_path)
            sync_to_drive(self.save_path)

            # Har best model ka numbered backup bhi rakhо
            backup_path = self.save_path.replace(".keras", f"_ep{epoch+1}_auc{auc:.4f}.keras")
            self.embedder.save(backup_path)
            print(f"  📦 Backup saved: {backup_path}")
        else:
            self.wait += 1
            print(f"  ⏳ No improvement. Patience: {self.wait}/{self.patience}  (Best so far: {self.best_auc:.4f})")
            if self.wait >= self.patience:
                print(f"\n  🛑 Early stopping! No improvement for {self.patience} epochs.")
                print(f"  Best AUC was: {self.best_auc:.4f}")
                self.model.stop_training = True


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    #maybe_mount_drive()  # Kaggle pe Drive nahi hoti

    # ── rclone install ────────────────────────────────────────────────────────
    import subprocess
    subprocess.run(['pip', 'install', 'rclone', '-q'], capture_output=True)
    # ⚠️ Pehli baar setup_rclone() call karo apne credentials ke saath
    # setup_rclone("CLIENT_ID", "CLIENT_SECRET", '{"access_token":"..."}')

    if not os.path.isdir(ALIGNED_DIR):
        raise FileNotFoundError(f"aligned_faces nahi mila: {ALIGNED_DIR}\nStep 1 pehle run karo!")

    person_to_paths, label_to_name, n_classes = build_dataset_index(ALIGNED_DIR)
    all_labels = list(person_to_paths.keys())
    train_labels, val_labels = train_test_split(all_labels, test_size=0.15, random_state=42)
    print(f"Train: {len(train_labels)} subjects, Val: {len(val_labels)} subjects")

    train_ds = make_tf_dataset(person_to_paths, train_labels, augment=True,  batch_size=BATCH_SIZE)
    val_ds   = make_tf_dataset(person_to_paths, val_labels,   augment=False, batch_size=BATCH_SIZE)

    # Actual steps calculate karo — repeat nahi, poora dataset ek baar
    train_size   = sum(len(person_to_paths[l]) for l in train_labels)
    ACTUAL_STEPS = train_size // BATCH_SIZE
    print(f"Train images: {train_size}, Actual steps/epoch: {ACTUAL_STEPS}")

    # ── GPU setup ─────────────────────────────────────────────────────────────
    gpus = tf.config.list_physical_devices('GPU')
    print(f"GPUs available: {len(gpus)}")

    embedder = build_embedder()
    if os.path.exists(EMBED_SAVE_PATH):
        print("Checkpoint mila! Resuming from saved embedder...")
        embedder = tf.keras.models.load_model(
            EMBED_SAVE_PATH, custom_objects={
                "ArcFaceLayer": ArcFaceLayer,
                "L2NormalizeLayer": L2NormalizeLayer
            })
    arcface_model = build_arcface_model(embedder, n_classes)
    embedder.summary()

    step_ckpt  = StepCheckpointCallback(arcface_model)
    saved_steps = 0
    if os.path.exists(STEPS_LOG_PATH):
        with open(STEPS_LOG_PATH) as f:
            saved_steps = int(f.read().strip())

    # ── Phase 1: Backbone frozen ──────────────────────────────────────────────
    P1_EPOCHS = 10  # Phase 1 epochs
    p1_done   = saved_steps >= (P1_EPOCHS * ACTUAL_STEPS)

    print("\n" + "="*50)
    print(f"PHASE 1: Backbone frozen ({P1_EPOCHS} epochs)")
    print("="*50)

    if p1_done:
        print("Phase 1 already complete — skipping!")
    else:
        completed_p1  = saved_steps // ACTUAL_STEPS
        remaining_p1  = P1_EPOCHS - completed_p1
        leftover_steps = ACTUAL_STEPS - (saved_steps % ACTUAL_STEPS)

        opt1    = optimizers.Adam(learning_rate=LR_INITIAL)
        trainer = ArcFaceTrainer(arcface_model, embedder, n_classes)
        trainer.compile(optimizer=opt1)
        cb1 = ValAUCCallback(embedder, person_to_paths, val_labels,
                             n_pairs=VAL_PAIRS, save_path=EMBED_SAVE_PATH, patience=6)

        if leftover_steps < ACTUAL_STEPS:
            print(f"Resuming incomplete epoch: {leftover_steps} steps")
            trainer.fit(train_ds, validation_data=val_ds, epochs=1,
                        steps_per_epoch=leftover_steps, callbacks=[cb1, step_ckpt])
            remaining_p1 -= 1

        if remaining_p1 > 0:
            trainer.fit(train_ds, validation_data=val_ds, epochs=remaining_p1,
                        steps_per_epoch=ACTUAL_STEPS, callbacks=[cb1, step_ckpt])

    # ── Phase 2: Unfreeze last 50 layers (EfficientNetB3 deeper hai) ─────────────
    print("\n" + "="*50)
    print(f"PHASE 2: Fine-tuning ({EPOCHS - P1_EPOCHS} epochs)")
    print("="*50)

    embedder.layers[1].trainable = True
    for layer in embedder.layers[1].layers[:-50]:
        layer.trainable = False
    print(f"Trainable layers: {sum(1 for l in embedder.layers[1].layers if l.trainable)}")

    opt2    = optimizers.Adam(learning_rate=LR_INITIAL / 10)  # 1e-4
    trainer = ArcFaceTrainer(arcface_model, embedder, n_classes)
    trainer.compile(optimizer=opt2)

    lr_cb = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1)
    cb2 = ValAUCCallback(embedder, person_to_paths, val_labels,
                         n_pairs=VAL_PAIRS, save_path=EMBED_SAVE_PATH, patience=10)

    trainer.fit(train_ds, validation_data=val_ds,
                epochs=EPOCHS - P1_EPOCHS, steps_per_epoch=ACTUAL_STEPS,
                callbacks=[lr_cb, cb2, step_ckpt])

    print(f"\nBest Val AUC: {cb2.best_auc:.4f}")
    print(f"Embedder saved: {EMBED_SAVE_PATH}")
    print("\nInference:")
    print("  embedder = tf.keras.models.load_model(EMBED_SAVE_PATH)")
    print("  sim = np.dot(embedder(img1), embedder(img2))  # > 0.5 = same person")


if __name__ == "__main__":
    main()