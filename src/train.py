"""Train the MobileNetV2 classifier (phase A: frozen backbone; phase B: partial fine-tuning).

    python -m src.train                 # full training with config/config.yaml
    python -m src.train --smoke         # tiny subset, 1 epoch per phase, writes to models/smoke/

Uses the split manifests in data/splits/ (created by `python -m src.dataset --make-splits`).
The test split is NOT loaded here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from . import config
from .dataset import load_arrays, load_labels, read_manifest
from .logging_setup import setup_logging

log = logging.getLogger(__name__)


def make_augmenter(acfg: dict):
    import keras
    from keras import layers
    mode = "horizontal_and_vertical" if acfg.get("vertical_flip") else "horizontal"
    aug = [layers.RandomFlip(mode)] if acfg.get("horizontal_flip", True) else []
    aug += [
        layers.RandomRotation(acfg["rotation_factor"], fill_mode="reflect"),
        layers.RandomTranslation(acfg["translation"], acfg["translation"], fill_mode="reflect"),
        layers.RandomZoom(acfg["zoom"], fill_mode="reflect"),
        layers.RandomBrightness(acfg["brightness"], value_range=(0, 255)),
        layers.RandomContrast(acfg["contrast"], value_range=(0, 255)),
    ]
    return keras.Sequential(aug, name="augmentation")


def make_dataset(x, y, batch_size, augmenter=None, shuffle=False, seed=0):
    import tensorflow as tf
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        ds = ds.shuffle(len(x), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)

    def to_float(img, lab):
        return tf.cast(img, tf.float32), lab

    ds = ds.map(to_float, num_parallel_calls=tf.data.AUTOTUNE)
    if augmenter is not None:
        ds = ds.map(lambda img, lab: (tf.clip_by_value(augmenter(img, training=True), 0.0, 255.0), lab),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def class_weights(y: np.ndarray, n_classes: int, ratio_limit: float) -> dict | None:
    counts = np.bincount(y, minlength=n_classes)
    if counts.min() == 0:
        raise ValueError(f"A class has no training images: {counts.tolist()}")
    if counts.max() / counts.min() <= ratio_limit:
        return None
    total = counts.sum()
    return {i: float(total / (n_classes * c)) for i, c in enumerate(counts)}


def subset_rows(rows, per_class: int, seed: int):
    rng = np.random.default_rng(seed)
    by = {}
    for r in rows:
        by.setdefault(r["label"], []).append(r)
    out = []
    for lab in sorted(by):
        idx = rng.permutation(len(by[lab]))[:per_class]
        out += [by[lab][i] for i in idx]
    return out


def train(smoke: bool = False, out_dir: Path | None = None, smoke_per_class: int = 12) -> dict:
    import keras
    import tensorflow as tf
    from .model import build_model, set_finetune

    cfg = config.get_config()
    tcfg, mcfg, seed = cfg["training"], cfg["model"], cfg["dataset"]["seed"]
    keras.utils.set_random_seed(seed)
    classes = load_labels()
    n_classes = len(classes)
    size = mcfg["image_size"]

    out_dir = Path(out_dir) if out_dir else (config.PROJECT_ROOT / "models" / "smoke" if smoke else config.path("keras_dir"))
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = config.path("reports_dir") / ("smoke" if smoke else "")
    reports.mkdir(parents=True, exist_ok=True)

    train_rows, val_rows = read_manifest("train"), read_manifest("val")
    if smoke:
        train_rows = subset_rows(train_rows, smoke_per_class, seed)
        val_rows = subset_rows(val_rows, max(2, smoke_per_class // 3), seed)
    t0 = time.time()
    x_tr, y_tr, _ = load_arrays(train_rows, size)
    x_va, y_va, _ = load_arrays(val_rows, size)
    log.info("Loaded train %s, val %s in %.1fs", x_tr.shape, x_va.shape, time.time() - t0)

    cw = class_weights(y_tr, n_classes, tcfg["class_weight_imbalance_ratio"])
    log.info("Class weights: %s", cw or "not used (classes balanced)")
    bs = tcfg["batch_size"] if not smoke else 8
    augmenter = make_augmenter(tcfg["augmentation"])
    ds_tr = make_dataset(x_tr, y_tr, bs, augmenter, shuffle=True, seed=seed)
    ds_va = make_dataset(x_va, y_va, bs)

    model = build_model(n_classes, size, mcfg["dropout"], mcfg.get("alpha", 1.0))
    best_path = out_dir / "best_model.keras"
    final_path = out_dir / "final_model.keras"
    history = {"phase": [], "epoch": []}

    def callbacks(phase, best_so_far):
        return [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=tcfg["early_stopping_patience"],
                                          restore_best_weights=True, verbose=1),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3,
                                              patience=tcfg["reduce_lr_patience"], min_lr=1e-7, verbose=1),
            keras.callbacks.ModelCheckpoint(str(best_path), monitor="val_loss", save_best_only=True,
                                            initial_value_threshold=best_so_far, verbose=1),
            keras.callbacks.CSVLogger(str(reports / f"training_log_{phase}.csv")),
        ]

    def record(h, phase):
        for k, v in h.history.items():
            history.setdefault(k, []).extend(float(x) for x in v)
        n = len(next(iter(h.history.values())))
        history["phase"] += [phase] * n
        history["epoch"] += list(range(1, n + 1))

    # Phase A: frozen backbone
    model.compile(optimizer=keras.optimizers.Adam(tcfg["head_learning_rate"]),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    ep_a = 1 if smoke else tcfg["head_epochs"]
    t_train = time.time()
    h = model.fit(ds_tr, validation_data=ds_va, epochs=ep_a, class_weight=cw,
                  callbacks=callbacks("A", None), verbose=2)
    record(h, "A")
    best_val = float(min(h.history["val_loss"]))

    # Phase B: fine-tune upper backbone
    n_trainable = 0
    if tcfg.get("finetune", True):
        n_trainable = set_finetune(model, tcfg["finetune_from_layer"])
        log.info("Fine-tuning %d backbone layers (from index %d)", n_trainable, tcfg["finetune_from_layer"])
        model.compile(optimizer=keras.optimizers.Adam(tcfg["finetune_learning_rate"]),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        ep_b = 1 if smoke else tcfg["finetune_epochs"]
        h = model.fit(ds_tr, validation_data=ds_va, epochs=ep_b, class_weight=cw,
                      callbacks=callbacks("B", best_val), verbose=2)
        record(h, "B")
    train_seconds = time.time() - t_train
    model.save(final_path)
    if not best_path.exists():
        model.save(best_path)

    (out_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "class_mapping.json").write_text(json.dumps({i: c for i, c in enumerate(classes)}, indent=2), encoding="utf-8")
    plot_history(history, reports / "training_curves.png")

    weights_hash = hashlib.sha1(best_path.read_bytes()).hexdigest()[:8]
    info = {
        "model_version": f"mobilenetv2-{datetime.now():%Y%m%d}-{weights_hash}" + ("-smoke" if smoke else ""),
        "created": datetime.now().isoformat(timespec="seconds"),
        "smoke": smoke,
        "classes": classes,
        "image_size": size,
        "train_images": int(len(y_tr)),
        "val_images": int(len(y_va)),
        "train_class_counts": {classes[k]: int(v) for k, v in sorted(Counter(y_tr.tolist()).items())},
        "class_weights": cw,
        "epochs_phase_a": history["phase"].count("A"),
        "epochs_phase_b": history["phase"].count("B"),
        "finetuned_backbone_layers": n_trainable,
        "best_val_loss": float(min(history["val_loss"])),
        "best_val_accuracy_at_best_loss": float(history["val_accuracy"][int(np.argmin(history["val_loss"]))]),
        "train_seconds": round(train_seconds, 1),
        "hardware": f"{platform.processor() or platform.machine()} ({platform.system()}), CPU only",
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "seed": seed,
        "config": {"training": tcfg, "model": mcfg},
    }
    info_path = out_dir.parent / ("smoke_model_info.json" if smoke else "model_info.json")
    if not smoke:
        info_path = config.path("model_info")
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    log.info("Training finished in %.1f min. Best model: %s", train_seconds / 60, best_path)
    return info


def plot_history(history: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(history["loss"])
    xs = np.arange(1, n + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key in zip(axes, ("loss", "accuracy")):
        ax.plot(xs, history[key], label=f"train {key}")
        ax.plot(xs, history[f"val_{key}"], label=f"val {key}")
        n_a = history["phase"].count("A")
        if n_a < n:
            ax.axvline(n_a + 0.5, color="grey", ls="--", label="start fine-tuning")
        ax.set_xlabel("epoch (cumulative)")
        ax.set_title(key)
        ax.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=110)
    plt.close(fig)


def main():
    setup_logging("train")
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny smoke-test run")
    args = ap.parse_args()
    info = train(smoke=args.smoke)
    print(json.dumps({k: info[k] for k in ("model_version", "best_val_loss", "best_val_accuracy_at_best_loss",
                                           "epochs_phase_a", "epochs_phase_b", "train_seconds")}, indent=2))


if __name__ == "__main__":
    main()
