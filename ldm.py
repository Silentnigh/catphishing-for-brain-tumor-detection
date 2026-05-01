"""
CATphishing Pipeline - ldm.py  (CPU Optimized)
Designed to train in reasonable time on a CPU:
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────

def sinusoidal_embedding(t, dim=64):
    """Sinusoidal timestep embedding."""
    half  = dim // 2
    freqs = tf.exp(
        -np.log(10000) * tf.cast(tf.range(half), tf.float32) / float(half - 1)
    )
    args = tf.cast(t, tf.float32)[:, None] * freqs[None, :]
    return tf.concat([tf.sin(args), tf.cos(args)], axis=-1)  # (B, dim)


class ResBlock(layers.Layer):
    """Lightweight residual block — BatchNorm (faster than GroupNorm on CPU)."""
    def __init__(self, filters, **kw):
        super().__init__(**kw)
        self.c1   = layers.Conv2D(filters, 3, padding="same", use_bias=False)
        self.c2   = layers.Conv2D(filters, 3, padding="same", use_bias=False)
        self.bn1  = layers.BatchNormalization()
        self.bn2  = layers.BatchNormalization()
        self.act  = layers.Activation("relu")   # relu faster than swish on CPU
        self.skip = layers.Conv2D(filters, 1, padding="same", use_bias=False)

    def call(self, x, training=False):
        h = self.act(self.bn1(self.c1(x), training=training))
        h = self.bn2(self.c2(h), training=training)
        return self.act(h + self.skip(x))


class SEBlock(layers.Layer):
    """Squeeze-Excitation channel attention — cheap and Keras-compatible."""
    def __init__(self, filters, ratio=4, **kw):
        super().__init__(**kw)
        self.gap    = layers.GlobalAveragePooling2D()
        self.dense1 = layers.Dense(max(filters // ratio, 8), activation="relu")
        self.dense2 = layers.Dense(filters, activation="sigmoid")
        self.reshape = layers.Reshape((1, 1, filters))
        self.mult   = layers.Multiply()

    def call(self, x, training=False):
        gap  = self.gap(x)
        attn = self.dense1(gap)
        attn = self.dense2(attn)
        attn = self.reshape(attn)
        return self.mult([x, attn])


# ─────────────────────────────────────────────────────────────
# VAE ENCODER   64×64 → latent 128
# Downsample: 64 → 32 → 16 → 8
# Max filters : 128  (fast on CPU)
# ─────────────────────────────────────────────────────────────

def build_encoder(img_size=64, latent_dim=128):
    inp = keras.Input(shape=(img_size, img_size, 1))
    x   = layers.Conv2D(32, 3, padding="same", activation="relu")(inp)

    for filters in [64, 128, 128]:
        x = ResBlock(filters)(x)
        x = layers.Conv2D(filters, 3, strides=2,
                          padding="same", activation="relu")(x)

    x = SEBlock(128)(x)                         # cheap channel attention
    x = layers.GlobalAveragePooling2D()(x)      # (B, 128)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.1)(x)

    z_mean    = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var",
                             kernel_initializer="zeros")(x)

    return keras.Model(inp, [z_mean, z_log_var], name="encoder")


# ─────────────────────────────────────────────────────────────
# VAE DECODER   latent 128 → 64×64
# Upsample: 8 → 16 → 32 → 64
# ─────────────────────────────────────────────────────────────

def build_decoder(img_size=64, latent_dim=128):
    start = img_size // 8    # = 8

    inp = keras.Input(shape=(latent_dim,))
    x   = layers.Dense(start * start * 128, activation="relu")(inp)
    x   = layers.Reshape((start, start, 128))(x)

    for filters in [128, 64, 32]:
        x = ResBlock(filters)(x)
        x = layers.Conv2DTranspose(filters, 4, strides=2,
                                   padding="same", activation="relu")(x)

    out = layers.Conv2D(1, 3, padding="same", activation="sigmoid")(x)
    return keras.Model(inp, out, name="decoder")


# ─────────────────────────────────────────────────────────────
# DENOISER   Small MLP-UNet on latent vectors
# ─────────────────────────────────────────────────────────────

def build_denoiser(latent_dim=128, time_dim=64):
    lat_in  = keras.Input(shape=(latent_dim,), name="noisy_latent")
    time_in = keras.Input(shape=(),            name="timestep")

    # Time embedding
    t = layers.Lambda(lambda x: sinusoidal_embedding(x, dim=time_dim))(time_in)
    t = layers.Dense(128, activation="relu")(t)
    t = layers.Dense(128, activation="relu")(t)

    def blk(x, units):
        tp = layers.Dense(units, activation="relu")(t)
        x  = layers.Dense(units)(x) + tp
        x  = layers.LayerNormalization()(x)
        x  = layers.Activation("relu")(x)
        return x

    # Encoder
    x  = layers.Dense(256, activation="relu")(lat_in)
    s1 = blk(x,  256)
    s2 = blk(s1, 512)
    s3 = blk(s2, 512)

    # Bottleneck
    x  = blk(s3, 512)

    # Decoder + skip connections
    x  = layers.Concatenate()([x, s3]);  x = blk(x, 512)
    x  = layers.Concatenate()([x, s2]);  x = blk(x, 256)
    x  = layers.Concatenate()([x, s1]);  x = blk(x, 256)

    out = layers.Dense(latent_dim)(x)
    return keras.Model([lat_in, time_in], out, name="denoiser")


# ─────────────────────────────────────────────────────────────
# NOISE SCHEDULE  (cosine)
# ─────────────────────────────────────────────────────────────

def cosine_schedule(steps):
    s  = 0.008
    t  = np.linspace(0, steps, steps + 1) / steps
    ab = np.cos((t + s) / (1 + s) * np.pi / 2) ** 2
    ab = ab / ab[0]
    b  = np.clip(1 - ab[1:] / ab[:-1], 1e-5, 0.02)   # clip max beta for stability
    return b.astype(np.float32)


# ─────────────────────────────────────────────────────────────
# LDM CLASS
# ─────────────────────────────────────────────────────────────

class LDM:
    def __init__(self, img_size=64, latent_dim=128, noise_steps=100):
        self.img_size    = img_size
        self.latent_dim  = latent_dim
        self.noise_steps = noise_steps

        self.encoder  = build_encoder(img_size, latent_dim)
        self.decoder  = build_decoder(img_size, latent_dim)
        self.denoiser = build_denoiser(latent_dim)

        self.betas      = cosine_schedule(noise_steps)
        self.alphas     = 1.0 - self.betas
        self.acp        = np.cumprod(self.alphas).astype(np.float32)
        self.sqrt_acp   = np.sqrt(self.acp).astype(np.float32)
        self.sqrt_1macp = np.sqrt(1 - self.acp).astype(np.float32)

        enc_p = self.encoder.count_params()
        dec_p = self.decoder.count_params()
        den_p = self.denoiser.count_params()
        print(f"\n  ── Model Parameters (CPU optimized) ──")
        print(f"     Encoder  : {enc_p:>8,}")
        print(f"     Decoder  : {dec_p:>8,}")
        print(f"     Denoiser : {den_p:>8,}")
        print(f"     Total    : {enc_p+dec_p+den_p:>8,}")
        print(f"  ─────────────────────────────────────")

    def _reparam(self, mu, lv):
        return mu + tf.exp(0.5 * lv) * tf.random.normal(tf.shape(mu))

    def _q_sample(self, z0, t_batch):
        noise   = tf.random.normal(tf.shape(z0))
        sa      = tf.gather(self.sqrt_acp,   t_batch)[:, None]
        s1a     = tf.gather(self.sqrt_1macp, t_batch)[:, None]
        return sa * z0 + s1a * noise, noise

    # ── VAE step ────────────────────────────────────────────
    @tf.function
    def _vae_step(self, x, opt):
        with tf.GradientTape() as tape:
            mu, lv  = self.encoder(x, training=True)
            z       = self._reparam(mu, lv)
            xr      = self.decoder(z, training=True)
            recon   = tf.reduce_mean(tf.square(x - xr))
            kl      = -0.5 * tf.reduce_mean(
                tf.reduce_sum(
                    1 + lv - tf.square(mu) - tf.exp(lv), axis=1))
            loss    = recon + 0.0002 * kl
        vs = self.encoder.trainable_variables + self.decoder.trainable_variables
        opt.apply_gradients(zip(tape.gradient(loss, vs), vs))
        return loss, recon

    # ── Denoiser step ────────────────────────────────────────
    @tf.function
    def _den_step(self, z0, opt):
        B      = tf.shape(z0)[0]
        t      = tf.random.uniform([B], 0, self.noise_steps, dtype=tf.int32)
        zn, noise = self._q_sample(z0, t)
        tf_t   = tf.cast(t, tf.float32)
        with tf.GradientTape() as tape:
            pred = self.denoiser([zn, tf_t], training=True)
            loss = tf.reduce_mean(tf.square(pred - noise))
        opt.apply_gradients(
            zip(tape.gradient(loss, self.denoiser.trainable_variables),
                self.denoiser.trainable_variables))
        return loss

    # ── Full training ────────────────────────────────────────
    def train(self, X_train, epochs=40, batch_size=16, center_id=0):
        n_batches = len(X_train) // batch_size
        print(f"\n{'─'*55}")
        print(f"  [Center {center_id+1}] Training LDM  (CPU mode)")
        print(f"  Images={X_train.shape[0]}  "
              f"Size={X_train.shape[1]}×{X_train.shape[2]}  "
              f"Latent={self.latent_dim}  Steps={self.noise_steps}")
        print(f"  Batches/epoch={n_batches}  BatchSize={batch_size}")
        print(f"{'─'*55}")

        ds = (tf.data.Dataset.from_tensor_slices(X_train)
              .shuffle(3000)
              .batch(batch_size)
              .prefetch(tf.data.AUTOTUNE))

        vae_opt = keras.optimizers.Adam(3e-4)
        den_opt = keras.optimizers.Adam(1e-4)

        vae_ep = max(epochs // 3, 10)   # ~15 epochs warmup
        den_ep = epochs - vae_ep

        # ── Phase 1: VAE ─────────────────────────────────────
        print(f"\n  Phase 1 — VAE warmup ({vae_ep} epochs)...")
        print(f"  (Each epoch ~{n_batches} steps — "
              f"expect ~1–3 min/epoch on CPU)\n")
        for ep in range(vae_ep):
            losses, recons = [], []
            for batch in ds:
                l, r = self._vae_step(batch, vae_opt)
                losses.append(float(l))
                recons.append(float(r))
            print(f"    Epoch {ep+1:3d}/{vae_ep}  "
                  f"loss={np.mean(losses):.5f}  "
                  f"recon={np.mean(recons):.5f}")

        # ── Phase 2: Joint ────────────────────────────────────
        print(f"\n  Phase 2 — Joint training ({den_ep} epochs)...")
        for ep in range(den_ep):
            vl_l, dl_l = [], []
            for batch in ds:
                vl, _ = self._vae_step(batch, vae_opt)
                mu, lv = self.encoder(batch, training=False)
                z0 = self._reparam(mu, lv)
                dl = self._den_step(z0, den_opt)
                vl_l.append(float(vl))
                dl_l.append(float(dl))
            print(f"    Epoch {ep+1:3d}/{den_ep}  "
                  f"VAE={np.mean(vl_l):.5f}  "
                  f"Denoiser={np.mean(dl_l):.6f}")

        print(f"\n  [Center {center_id+1}] ✅ Done.\n")

    # ── Generate ─────────────────────────────────────────────
    def generate(self, num_samples=300):
        """Reverse diffusion — fast on CPU with 100 steps."""
        print(f"  Generating {num_samples} images "
              f"({self.noise_steps} steps)...")
        z = tf.random.normal([num_samples, self.latent_dim])

        for t in reversed(range(self.noise_steps)):
            tb   = tf.fill([num_samples], tf.cast(t, tf.float32))
            pred = self.denoiser([z, tb], training=False)
            z    = (1.0 / np.sqrt(self.alphas[t])) * (
                   z - (self.betas[t] / self.sqrt_1macp[t]) * pred)
            if t > 0:
                z += np.sqrt(self.betas[t]) * tf.random.normal(tf.shape(z))

        imgs = self.decoder(z, training=False).numpy()

        # Per-image contrast stretch for realistic MRI look
        out = np.zeros_like(imgs)
        for i in range(len(imgs)):
            p2, p98 = np.percentile(imgs[i], 2), np.percentile(imgs[i], 98)
            out[i]  = np.clip((imgs[i] - p2) / (p98 - p2 + 1e-8), 0, 1)

        print(f"  ✅ Generated {out.shape[0]} images  "
              f"range=[{out.min():.3f}, {out.max():.3f}]")
        return out.astype(np.float32)

    # ── Save / Load ──────────────────────────────────────────
    def save(self, prefix):
        self.encoder.save_weights(f"{prefix}_encoder.weights.h5")
        self.decoder.save_weights(f"{prefix}_decoder.weights.h5")
        self.denoiser.save_weights(f"{prefix}_denoiser.weights.h5")
        print(f"  💾 Saved → {prefix}")

    def load(self, prefix):
        self.encoder.load_weights(f"{prefix}_encoder.weights.h5")
        self.decoder.load_weights(f"{prefix}_decoder.weights.h5")
        self.denoiser.load_weights(f"{prefix}_denoiser.weights.h5")


if __name__ == "__main__":
    from data_setup import load_all_centers, IMG_SIZE, LATENT_DIM, NOISE_STEPS
    centers = load_all_centers()
    ldm = LDM(img_size=IMG_SIZE, latent_dim=LATENT_DIM, noise_steps=NOISE_STEPS)
    ldm.train(centers[0]["X_train"], epochs=3, batch_size=8, center_id=0)
    synth = ldm.generate(4)
    print(f"Shape={synth.shape}")
    print(" CPU LDM OK.")