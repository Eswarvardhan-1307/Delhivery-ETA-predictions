"""
=============================================================================
  SunNET  —  Domain-Specific Spatial Feature Extractor  (2D CNN)
  Part 1 of 3  :  SunNET  →  ConvLSTM  →  LSTM/GRU
  Target GPU   :  Kaggle P100  (16 GB VRAM)
  Input        :  (batch, SEQ_LEN, 64, 64, 3)
  Output       :  (batch, SEQ_LEN, 8, 8, 128)  — spatiotemporal feature maps
                  ready to be fed into ConvLSTM
=============================================================================

Architecture Summary
────────────────────
Input Frame (64×64×3)
    │
    ▼
[SunNET Encoder]
    ├─ Block 1 : Conv2D(32, 3×3) → BN → ReLU → Conv2D(32, 3×3) → BN → ReLU
    │            MaxPool(2×2)  ──→  32×32×32
    │
    ├─ Block 2 : Conv2D(64, 3×3) → BN → ReLU → Conv2D(64, 3×3) → BN → ReLU
    │            MaxPool(2×2)  ──→  16×16×64
    │
    ├─ Block 3 : Conv2D(128, 3×3) → BN → ReLU → Conv2D(128, 3×3) → BN → ReLU
    │            MaxPool(2×2)  ──→  8×8×128
    │
    ├─ Attention Gate (Channel + Spatial) — solar-region focus
    │
    └─ Output per frame : (8, 8, 128)

TimeDistributed(SunNET) applied across SEQ_LEN frames
    → Output : (batch, SEQ_LEN, 8, 8, 128)  ← ConvLSTM input
=============================================================================
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers, backend as K
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ─────────────────────────────────────────────
# 0.  SEEDS & GPU CONFIG
# ─────────────────────────────────────────────
SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

# Mixed precision → speeds up P100, halves VRAM for activations
tf.keras.mixed_precision.set_global_policy("mixed_float16")
print(f"  Compute dtype : {tf.keras.mixed_precision.global_policy().compute_dtype}")
print(f"  Variable dtype: {tf.keras.mixed_precision.global_policy().variable_dtype}")

# ─────────────────────────────────────────────
# 1.  CONSTANTS
# ─────────────────────────────────────────────
IMG_H    = 64
IMG_W    = 64
IMG_C    = 3
SEQ_LEN  = 8
L2_REG   = 1e-4
DROP     = 0.3

# ─────────────────────────────────────────────
# 2.  BUILDING BLOCKS
# ─────────────────────────────────────────────

def conv_bn_relu(x, filters, kernel=3, stride=1, name_prefix=""):
    """Conv2D → BatchNorm → ReLU with L2 regularisation."""
    x = layers.Conv2D(
        filters,
        kernel_size=kernel,
        strides=stride,
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizers.l2(L2_REG),
        name=f"{name_prefix}_conv",
    )(x)
    x = layers.BatchNormalization(name=f"{name_prefix}_bn")(x)
    x = layers.Activation("relu", name=f"{name_prefix}_relu")(x)
    return x


def residual_conv_block(x, filters, name_prefix="res"):
    """
    Double-conv residual block:
        Input → Conv→BN→ReLU → Conv→BN → (+shortcut) → ReLU
    If channel dims differ, a 1×1 projection is used as shortcut.
    """
    shortcut = x

    x = conv_bn_relu(x, filters, kernel=3, name_prefix=f"{name_prefix}_a")
    x = layers.Conv2D(
        filters,
        kernel_size=3,
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizers.l2(L2_REG),
        name=f"{name_prefix}_b_conv",
    )(x)
    x = layers.BatchNormalization(name=f"{name_prefix}_b_bn")(x)

    # project shortcut if needed
    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(
            filters, kernel_size=1, padding="same", use_bias=False,
            name=f"{name_prefix}_proj"
        )(shortcut)
        shortcut = layers.BatchNormalization(name=f"{name_prefix}_proj_bn")(shortcut)

    x = layers.Add(name=f"{name_prefix}_add")([x, shortcut])
    x = layers.Activation("relu", name=f"{name_prefix}_out")(x)
    return x


def channel_attention(x, ratio=8, name_prefix="ca"):
    """
    Squeeze-and-Excitation channel attention.
    Helps SunNET focus on solar-irradiance-relevant feature channels.
    """
    C = x.shape[-1]
    # Squeeze
    gap = layers.GlobalAveragePooling2D(name=f"{name_prefix}_gap")(x)
    gmp = layers.GlobalMaxPooling2D(   name=f"{name_prefix}_gmp")(x)
    # Excitation
    def excite(v):
        v = layers.Dense(C // ratio, activation="relu",
                         kernel_regularizer=regularizers.l2(L2_REG),
                         name=f"{name_prefix}_fc1")(v)
        v = layers.Dense(C, name=f"{name_prefix}_fc2")(v)
        return v
    att = layers.Add(name=f"{name_prefix}_sum")([excite(gap), excite(gmp)])
    att = layers.Activation("sigmoid", name=f"{name_prefix}_sig")(att)
    att = layers.Reshape((1, 1, C), name=f"{name_prefix}_reshape")(att)
    return layers.Multiply(name=f"{name_prefix}_out")([x, att])


def spatial_attention(x, name_prefix="sa"):
    """
    CBAM-style spatial attention.
    Helps focus on cloud/sun regions in the sky image.
    """
    avg_f = tf.reduce_mean(x, axis=-1, keepdims=True)
    max_f = tf.reduce_max( x, axis=-1, keepdims=True)
    concat = layers.Concatenate(axis=-1, name=f"{name_prefix}_concat")(
        [avg_f, max_f]
    )
    att = layers.Conv2D(
        1, kernel_size=7, padding="same", use_bias=False,
        name=f"{name_prefix}_conv"
    )(concat)
    att = layers.Activation("sigmoid", name=f"{name_prefix}_sig")(att)
    return layers.Multiply(name=f"{name_prefix}_out")([x, att])


# ─────────────────────────────────────────────
# 3.  SunNET SINGLE-FRAME ENCODER
# ─────────────────────────────────────────────

def build_sunnet_frame_encoder(
    input_shape=(IMG_H, IMG_W, IMG_C),
    name="SunNET_FrameEncoder",
):
    """
    Processes ONE sky-image frame.
    Returns a Keras Model:
        Input  : (H, W, C)         = (64, 64, 3)
        Output : (H/8, W/8, 128)   = (8,  8,  128)
    """
    inp = layers.Input(shape=input_shape, name="frame_input")

    # ── Block 1 : 64×64×3  →  32×32×32 ──────────────────────────────────
    x = residual_conv_block(inp, filters=32, name_prefix="blk1")
    x = layers.MaxPooling2D(pool_size=2, name="pool1")(x)
    x = layers.Dropout(DROP * 0.5, name="drop1")(x)        # light dropout early

    # ── Block 2 : 32×32×32  →  16×16×64 ─────────────────────────────────
    x = residual_conv_block(x, filters=64, name_prefix="blk2")
    x = layers.MaxPooling2D(pool_size=2, name="pool2")(x)
    x = layers.Dropout(DROP * 0.5, name="drop2")(x)

    # ── Block 3 : 16×16×64  →  8×8×128 ──────────────────────────────────
    x = residual_conv_block(x, filters=128, name_prefix="blk3")
    x = layers.MaxPooling2D(pool_size=2, name="pool3")(x)

    # ── Dual Attention Gate ───────────────────────────────────────────────
    x = channel_attention(x, ratio=8, name_prefix="ca")
    x = spatial_attention(x,          name_prefix="sa")

    # ── Final refinement conv ─────────────────────────────────────────────
    x = conv_bn_relu(x, filters=128, kernel=1, name_prefix="refine")
    x = layers.Dropout(DROP, name="drop3")(x)

    # Output : (8, 8, 128)
    out = layers.Conv2D(
        128, kernel_size=1, padding="same",
        dtype="float32",                   # keep output fp32 for ConvLSTM
        name="frame_features"
    )(x)

    model = models.Model(inputs=inp, outputs=out, name=name)
    return model


# ─────────────────────────────────────────────
# 4.  TimeDistributed SunNET  (sequence wrapper)
# ─────────────────────────────────────────────

def build_sunnet_sequence(
    seq_len=SEQ_LEN,
    frame_shape=(IMG_H, IMG_W, IMG_C),
    name="SunNET_Sequence",
):
    """
    Wraps the frame encoder with TimeDistributed so it processes
    all SEQ_LEN frames in parallel.

    Input  : (batch, SEQ_LEN, 64, 64, 3)
    Output : (batch, SEQ_LEN, 8,  8,  128)   ← ConvLSTM-ready
    """
    inp = layers.Input(shape=(seq_len, *frame_shape), name="sequence_input")

    # Build the shared frame encoder
    frame_encoder = build_sunnet_frame_encoder(frame_shape)

    # Apply to every time step
    x = layers.TimeDistributed(frame_encoder, name="TD_SunNET")(inp)

    model = models.Model(inputs=inp, outputs=x, name=name)
    return model


# ─────────────────────────────────────────────
# 5.  BUILD & INSPECT
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("  Building SunNET Frame Encoder …")
frame_model = build_sunnet_frame_encoder()
frame_model.summary(line_length=80)

print("\n" + "=" * 60)
print("  Building SunNET Sequence (TimeDistributed) …")
seq_model = build_sunnet_sequence()
seq_model.summary(line_length=80)

# Parameter count
total_params = frame_model.count_params()
print(f"\n  SunNET frame encoder parameters : {total_params:,}")
print(f"  (shared weights across {SEQ_LEN} time steps via TimeDistributed)")

# ─────────────────────────────────────────────
# 6.  DUMMY FORWARD PASS — SHAPE VERIFICATION
# ─────────────────────────────────────────────
print("\n[Shape Check] Running dummy forward pass …")
dummy_seq = tf.zeros((2, SEQ_LEN, IMG_H, IMG_W, IMG_C), dtype=tf.float32)
out = seq_model(dummy_seq, training=False)

print(f"  Input  shape : {dummy_seq.shape}")
print(f"  Output shape : {out.shape}")
assert out.shape == (2, SEQ_LEN, 8, 8, 128), \
    f"Unexpected output shape: {out.shape}"
print("  Shape assertion PASSED ✓")

# ─────────────────────────────────────────────
# 7.  COMPILE (standalone test; in full pipeline
#     SunNET is a sub-module, not compiled alone)
# ─────────────────────────────────────────────
frame_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="mse",
    metrics=["mae"],
)
print("\n  SunNET compiled for standalone test ✓")

# ─────────────────────────────────────────────
# 8.  ARCHITECTURE VISUALISATION (text diagram)
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("""
  SunNET Architecture — Spatial Feature Extractor
  ─────────────────────────────────────────────────

  Input  (64 × 64 × 3)  — sky image frame
       │
  ┌────┴───────────────────────────────────────┐
  │  Block 1  ResConv × 2   filters=32         │
  │           MaxPool 2×2                       │
  │           → (32 × 32 × 32)                  │
  ├─────────────────────────────────────────────┤
  │  Block 2  ResConv × 2   filters=64         │
  │           MaxPool 2×2                       │
  │           → (16 × 16 × 64)                  │
  ├─────────────────────────────────────────────┤
  │  Block 3  ResConv × 2   filters=128        │
  │           MaxPool 2×2                       │
  │           → (8 × 8 × 128)                   │
  ├─────────────────────────────────────────────┤
  │  Channel Attention (SE)  ratio=8           │
  │  Spatial Attention (CBAM-style)            │
  ├─────────────────────────────────────────────┤
  │  Refinement Conv 1×1 → 128                 │
  └────┬───────────────────────────────────────┘
       │
  Output  (8 × 8 × 128)  — solar-aware feature map
       │
  TimeDistributed across SEQ_LEN=8 frames
       │
  Sequence output  (8 × SEQ_LEN × 8 × 8 × 128)
       │
       └── → ConvLSTM (Part 2)
""")

# ─────────────────────────────────────────────
# 9.  SAVE MODEL WEIGHTS SCHEMA (no weights yet,
#     just the architecture JSON for reference)
# ─────────────────────────────────────────────
import json, pathlib
save_dir = pathlib.Path("/kaggle/working/sunnet")
save_dir.mkdir(parents=True, exist_ok=True)

arch_json = seq_model.to_json()
with open(save_dir / "sunnet_architecture.json", "w") as f:
    json.dump(json.loads(arch_json), f, indent=2)

seq_model.save_weights(str(save_dir / "sunnet_init_weights.h5"))
print(f"\n  Architecture JSON → {save_dir}/sunnet_architecture.json")
print(f"  Init weights      → {save_dir}/sunnet_init_weights.h5")

# ─────────────────────────────────────────────
# 10.  EXPORT — returns for import by ConvLSTM module
# ─────────────────────────────────────────────
def get_sunnet_sequence_model(**kwargs):
    """
    Call this from the ConvLSTM / full-pipeline notebook:
        from sunnet_2dcnn import get_sunnet_sequence_model
        sunnet = get_sunnet_sequence_model()
    """
    return build_sunnet_sequence(**kwargs)


print("\n" + "=" * 60)
print("  SunNET ready.  Next → ConvLSTM (Part 2)")
print("=" * 60)
