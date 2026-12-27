"""
LeafGuard - reproducible benchmark trainer.

One model per run. Every run appends to results.json, which is the single
source of truth for every number that appears in the README, the resume,
the Space and anywhere else.

    python train.py --model densenet121 --data-dir /path/to/plantvillage/color

Models: densenet121 | resnet50 | efficientnetb0 | efficientnetb0_cbam | hybrid
"""

import argparse
import json
import os
import random
from datetime import datetime, timezone

import numpy as np
import tensorflow as tf

# TensorFlow 2.16+ ships Keras 3 as a standalone package. Importing it
# directly (rather than through tf.keras) is what exposes keras.saving,
# which the custom-layer registration below needs.
try:
    import keras
    from keras import layers
except ImportError:                      # pragma: no cover - TF 2.15 and older
    from tensorflow import keras
    from tensorflow.keras import layers

SEED = 42
IMG_SIZE = (224, 224)
AUTOTUNE = tf.data.AUTOTUNE


def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# ---------------------------------------------------------------------------
# Custom layers
# ---------------------------------------------------------------------------
@keras.saving.register_keras_serializable(package="leafguard")
class CBAM(layers.Layer):
    """Convolutional Block Attention Module: channel attention, then spatial."""

    def __init__(self, reduction=8, kernel_size=7, **kwargs):
        super().__init__(**kwargs)
        self.reduction = reduction
        self.kernel_size = kernel_size

    def build(self, input_shape):
        c = int(input_shape[-1])
        hidden = max(c // self.reduction, 1)
        # Sublayers must use this layer's own dtype policy. Otherwise they take
        # the global one, and a model trained in mixed_float16 fails to load
        # anywhere the global policy is float32 (e.g. a CPU Space).
        dt = self.dtype_policy
        self.shared_1 = layers.Dense(hidden, activation="relu", use_bias=False, dtype=dt)
        self.shared_2 = layers.Dense(c, use_bias=False, dtype=dt)
        self.spatial = layers.Conv2D(
            1, self.kernel_size, padding="same", activation="sigmoid",
            use_bias=False, dtype=dt
        )
        super().build(input_shape)

    def call(self, x):
        avg = tf.reduce_mean(x, axis=[1, 2], keepdims=True)
        mx = tf.reduce_max(x, axis=[1, 2], keepdims=True)
        channel = tf.nn.sigmoid(self.shared_2(self.shared_1(avg))
                                + self.shared_2(self.shared_1(mx)))
        x = x * channel

        avg_s = tf.reduce_mean(x, axis=-1, keepdims=True)
        max_s = tf.reduce_max(x, axis=-1, keepdims=True)
        x = x * self.spatial(tf.concat([avg_s, max_s], axis=-1))
        return x

    def get_config(self):
        cfg = super().get_config()
        cfg.update(reduction=self.reduction, kernel_size=self.kernel_size)
        return cfg


@keras.saving.register_keras_serializable(package="leafguard")
class TransformerEncoder(layers.Layer):
    """Pre-norm transformer encoder block."""

    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout = dropout

        dt = self.dtype_policy  # same reason as in CBAM.build
        self.norm1 = layers.LayerNormalization(epsilon=1e-6, dtype=dt)
        self.attn = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout,
            dtype=dt
        )
        self.norm2 = layers.LayerNormalization(epsilon=1e-6, dtype=dt)
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="gelu", dtype=dt),
            layers.Dropout(dropout, dtype=dt),
            layers.Dense(embed_dim, dtype=dt),
        ])
        self.drop = layers.Dropout(dropout, dtype=dt)

    def build(self, input_shape):
        # Sublayers are created in __init__, so Keras 3 needs them built
        # explicitly here or it flags the layer as having unbuilt state.
        self.norm1.build(input_shape)
        self.attn.build(input_shape, input_shape)
        self.norm2.build(input_shape)
        self.ffn.build(input_shape)
        super().build(input_shape)

    def call(self, x, training=False):
        h = self.norm1(x)
        x = x + self.drop(self.attn(h, h, training=training), training=training)
        x = x + self.ffn(self.norm2(x), training=training)
        return x

    def get_config(self):
        cfg = super().get_config()
        cfg.update(embed_dim=self.embed_dim, num_heads=self.num_heads,
                   ff_dim=self.ff_dim, dropout=self.dropout)
        return cfg


@keras.saving.register_keras_serializable(package="leafguard")
class AddPositionEmbedding(layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, input_shape):
        self.pos = self.add_weight(
            name="pos_embedding",
            shape=(1, int(input_shape[1]), int(input_shape[2])),
            initializer="random_normal",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, x):
        return x + self.pos


# ---------------------------------------------------------------------------
# Model registry
#
# THE IMPORTANT PART: each backbone ships its own preprocess_input, and they
# disagree. DenseNet scales to [0,1] then normalises by ImageNet statistics.
# ResNet50 subtracts a BGR mean from [0,255]. EfficientNet does NOTHING,
# because it carries its own Normalization layer inside the graph and expects
# raw [0,255] input.
#
# Rescaling 1/255 before EfficientNet normalises twice, and the model never
# recovers. That is why EfficientNetB0 sat at 0.41 in the first benchmark
# while DenseNet121 reached 0.99 on identical data. Never hand-roll this:
# always use the backbone's own preprocess_input on raw [0,255] tensors.
# ---------------------------------------------------------------------------
BACKBONES = {
    "densenet121": (keras.applications.DenseNet121,
                    keras.applications.densenet.preprocess_input),
    "resnet50": (keras.applications.ResNet50,
                 keras.applications.resnet.preprocess_input),
    "efficientnetb0": (keras.applications.EfficientNetB0,
                       keras.applications.efficientnet.preprocess_input),
    "efficientnetb0_cbam": (keras.applications.EfficientNetB0,
                            keras.applications.efficientnet.preprocess_input),
    "hybrid": (keras.applications.EfficientNetB0,
               keras.applications.efficientnet.preprocess_input),
}


def build_model(name, num_classes, embed_dim=256, depth=4, heads=8):
    backbone_fn, _ = BACKBONES[name]
    backbone = backbone_fn(include_top=False, weights="imagenet",
                           input_shape=(*IMG_SIZE, 3))
    backbone.trainable = False

    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    x = backbone(inputs, training=False)

    if name == "hybrid":
        x = layers.Conv2D(embed_dim, 1, name="patch_proj")(x)
        h, w = x.shape[1], x.shape[2]
        x = layers.Reshape((h * w, embed_dim))(x)
        x = AddPositionEmbedding()(x)
        for i in range(depth):
            x = TransformerEncoder(embed_dim, heads, embed_dim * 4,
                                   name=f"encoder_{i}")(x)
        x = layers.LayerNormalization(epsilon=1e-6)(x)
        x = layers.GlobalAveragePooling1D()(x)
    else:
        if name == "efficientnetb0_cbam":
            x = CBAM()(x)
        x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(0.3)(x)
    # dtype float32 even under a mixed_float16 policy: softmax in fp16
    # overflows and produces NaN losses.
    outputs = layers.Dense(num_classes, activation="softmax",
                           dtype="float32", name="predictions")(x)

    model = keras.Model(inputs, outputs, name=name)
    model.backbone = backbone
    return model


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def make_datasets(data_dir, batch_size, preprocess):
    train_raw = keras.utils.image_dataset_from_directory(
        data_dir, validation_split=0.2, subset="training", seed=SEED,
        image_size=IMG_SIZE, batch_size=batch_size, label_mode="int")
    # DO NOT pass shuffle=False here, however tempting a deterministic
    # validation order looks. image_dataset_from_directory shuffles the file
    # list inside index_directory BEFORE carving off the split, so an
    # unshuffled validation call slices a different (alphabetical) list than
    # the shuffled training call excluded. Measured on a 5-class fixture:
    # 79% of validation images also appeared in training, and validation
    # collapsed to one class. Both calls must shuffle with the same seed.
    val_raw = keras.utils.image_dataset_from_directory(
        data_dir, validation_split=0.2, subset="validation", seed=SEED,
        image_size=IMG_SIZE, batch_size=batch_size, label_mode="int")

    # Guard, so this class of bug can never silently inflate a number again.
    leaked = set(train_raw.file_paths) & set(val_raw.file_paths)
    if leaked:
        raise RuntimeError(
            f"Train/validation leakage: {len(leaked)} files appear in both "
            f"splits. Refusing to train - any accuracy would be meaningless.")
    val_classes = {os.path.basename(os.path.dirname(p)) for p in val_raw.file_paths}
    if len(val_classes) != len(train_raw.class_names):
        raise RuntimeError(
            f"Validation set covers only {len(val_classes)} of "
            f"{len(train_raw.class_names)} classes - the split is wrong.")

    class_names = list(train_raw.class_names)

    augment = keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.1),
    ], name="augment")

    # Images arrive as float32 in [0, 255]. preprocess_input is applied LAST
    # and is the only normalisation in the pipeline.
    train = (train_raw
             .map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=AUTOTUNE)
             .map(lambda x, y: (preprocess(x), y), num_parallel_calls=AUTOTUNE)
             .prefetch(AUTOTUNE))
    val = (val_raw
           .map(lambda x, y: (preprocess(x), y), num_parallel_calls=AUTOTUNE)
           .prefetch(AUTOTUNE))
    return train, val, class_names, train_raw.cardinality().numpy(), val_raw.cardinality().numpy()


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def write_reports(model, val_ds, class_names, name, outdir):
    from sklearn.metrics import classification_report, confusion_matrix
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y_true, y_pred = [], []
    for xb, yb in val_ds:
        y_true.append(yb.numpy())
        y_pred.append(np.argmax(model.predict(xb, verbose=0), axis=1))
    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)

    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    rpt_path = os.path.join(outdir, f"{name}_classification_report.txt")
    with open(rpt_path, "w") as fh:
        fh.write(f"Classification Report for {name}:\n\n{report}")

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(14, 12))
    ax.imshow(cm, cmap="Greens")
    ax.set_title(f"{name} - confusion matrix ({len(y_true)} validation images)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=6)
    ax.set_yticklabels(class_names, fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{name}_confusion_matrix.png"), dpi=150)
    plt.close(fig)

    acc = float((y_true == y_pred).mean())
    return acc, len(y_true), rpt_path


def update_results(path, entry):
    results = {}
    if os.path.exists(path):
        with open(path) as fh:
            results = json.load(fh)
    results[entry["model"]] = entry
    with open(path, "w") as fh:
        json.dump(results, fh, indent=2)

    # Regenerate the benchmark table so no number is ever typed by hand.
    rows = sorted(results.values(), key=lambda r: -r["val_accuracy"])
    lines = [
        "<!-- generated by train.py - do not edit by hand -->",
        "| Model | Validation accuracy | Params | Trained |",
        "| --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['val_accuracy']:.4f} | "
            f"{r['params']:,} | {r['timestamp'][:10]} |"
        )
    lines.append("")
    lines.append(f"Validation set: {rows[0]['val_images']:,} images, "
                 f"{rows[0]['num_classes']} classes.")
    with open(os.path.join(os.path.dirname(path) or ".", "RESULTS.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(BACKBONES))
    ap.add_argument("--data-dir", required=True,
                    help="PlantVillage colour directory (38 class subfolders)")
    ap.add_argument("--epochs", type=int, default=10, help="frozen-backbone epochs")
    ap.add_argument("--finetune-epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--unfreeze", type=int, default=40,
                    help="how many backbone layers to unfreeze when fine-tuning")
    ap.add_argument("--embed-dim", type=int, default=256,
                    help="hybrid only: transformer embedding dimension")
    ap.add_argument("--depth", type=int, default=4,
                    help="hybrid only: number of transformer encoder blocks")
    ap.add_argument("--heads", type=int, default=8,
                    help="hybrid only: attention heads per block")
    ap.add_argument("--tag", default="",
                    help="suffix for the run name used in models/, reports/ and "
                         "results.json, so variants never overwrite each other")
    ap.add_argument("--mixed-precision", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="fp16 compute on tensor-core GPUs: ~2x faster and "
                         "roughly half the activation memory (default: on)")
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()
    run_name = args.model + args.tag

    set_seeds()
    gpus = tf.config.list_physical_devices("GPU")
    print(f"TensorFlow {tf.__version__} | GPUs: {len(gpus)}")
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)
    if not gpus:
        print("WARNING: no GPU visible. Training on CPU will take many hours.")

    if args.mixed_precision and gpus:
        keras.mixed_precision.set_global_policy("mixed_float16")
        print("mixed precision: mixed_float16 (loss scaling handled by Keras)")
    else:
        print("mixed precision: off (float32)")

    os.makedirs(os.path.join(args.outdir, "models"), exist_ok=True)
    os.makedirs(os.path.join(args.outdir, "reports"), exist_ok=True)

    # CSVLogger appends so that stage 2 does not overwrite stage 1. Start from
    # a clean file, or separate invocations would accumulate in it.
    history_csv = os.path.join(args.outdir, "reports", f"{run_name}_history.csv")
    if os.path.exists(history_csv):
        os.remove(history_csv)

    _, preprocess = BACKBONES[args.model]
    train, val, class_names, n_train, n_val = make_datasets(
        args.data_dir, args.batch_size, preprocess)
    print(f"{len(class_names)} classes | {n_train} train batches | {n_val} val batches")

    model = build_model(args.model, len(class_names), embed_dim=args.embed_dim,
                        depth=args.depth, heads=args.heads)
    ckpt = os.path.join(args.outdir, "models", f"{run_name}.keras")

    callbacks = [
        keras.callbacks.ModelCheckpoint(ckpt, monitor="val_accuracy",
                                        save_best_only=True, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.CSVLogger(history_csv, append=True),
    ]

    # Stage 1: frozen backbone, train the head.
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(train, validation_data=val, epochs=args.epochs, callbacks=callbacks)

    # Stage 2: unfreeze the top of the backbone, fine-tune at a low LR.
    if args.finetune_epochs > 0:
        model.backbone.trainable = True
        for layer in model.backbone.layers[:-args.unfreeze]:
            layer.trainable = False
        for layer in model.backbone.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False  # keep BN statistics frozen
        model.compile(optimizer=keras.optimizers.Adam(1e-5),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(train, validation_data=val,
                  epochs=args.epochs + args.finetune_epochs,
                  initial_epoch=args.epochs, callbacks=callbacks)

    # Score and ship the best checkpoint. Reloading with compile=False is what
    # drops the optimizer state: Keras 3's .keras saver ignores
    # include_optimizer=False. Scoring this same model means the reported
    # number always belongs to the weights in the inference file.
    model = keras.models.load_model(ckpt, compile=False)
    acc, n_images, rpt = write_reports(
        model, val, class_names, run_name, os.path.join(args.outdir, "reports"))

    final = os.path.join(args.outdir, "models", f"{run_name}_inference.keras")
    model.save(final)

    with open(os.path.join(args.outdir, "class_names.json"), "w") as fh:
        json.dump(class_names, fh, indent=1)

    update_results(os.path.join(args.outdir, "results.json"), {
        "model": run_name,
        "val_accuracy": acc,
        "val_images": n_images,
        "num_classes": len(class_names),
        "params": int(model.count_params()),
        "epochs": args.epochs + args.finetune_epochs,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "report": os.path.relpath(rpt, args.outdir),
        "weights": os.path.relpath(final, args.outdir),
    })

    print(f"\n{run_name}: validation accuracy {acc:.4f} on {n_images} images")
    print(f"weights  -> {final}")
    print(f"report   -> {rpt}")
    print("results.json and RESULTS.md updated.")


if __name__ == "__main__":
    main()
