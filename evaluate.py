"""
CATphishing Pipeline - Step 5: Evaluation + Full Pipeline Runner
Compares CATphishing (trained on synthetic data) vs Baseline (trained on real data)
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os

from data_setup import (load_all_centers, NUM_CENTERS, IMG_SIZE,
                        LATENT_DIM, NOISE_STEPS, SYNTHETIC_PER_CENTER,
                        EPOCHS_LDM, EPOCHS_CLF, BATCH_SIZE, NUM_CLASSES)
from ldm import LDM
from server_and_classifier import CentralServer, train_classifier, build_classifier


# ─────────────────────────────────────────────────────────────
# FULL CATPHISHING PIPELINE
# ─────────────────────────────────────────────────────────────

def run_catphishing_pipeline(centers):
    print("\n" + "█" * 60)
    print("  🚀 CATphishing Pipeline")
    print("█" * 60)

    # ── Step 1: Already done (centers loaded) ──────────────
    print("\n📦 Step 1: Multi-center MRI data loaded.")

    # ── Step 2: Train LDM at each center ───────────────────
    print("\n🧠 Step 2: Training LDMs locally at each center...")
    ldms = {}
    for c in range(NUM_CENTERS):
        ldm = LDM(img_size=IMG_SIZE, latent_dim=LATENT_DIM,
                  noise_steps=NOISE_STEPS)
        ldm.train(centers[c]["X_train"], epochs=EPOCHS_LDM,
                  batch_size=BATCH_SIZE, center_id=c)
        ldm.save(f"saved_models/center_{c}_ldm")
        ldms[c] = ldm

    # ── Step 3: Server generates synthetic data ─────────────
    print("\n🏥 Step 3: Central server generating synthetic MRI data...")
    server = CentralServer(ldms, synthetic_per_center=SYNTHETIC_PER_CENTER)
    X_syn, y_syn = server.generate_synthetic_dataset()

    # ── Step 4: Train classifier on synthetic data ──────────
    print("\n🎯 Step 4: Training classifier on synthetic data...")
    X_tr, X_v, y_tr, y_v = train_test_split(
        X_syn, y_syn, test_size=0.2, random_state=42, stratify=y_syn)
    catphish_model, catphish_history = train_classifier(
        X_tr, y_tr, X_v, y_v,
        img_size=IMG_SIZE, num_classes=NUM_CLASSES,
        epochs=EPOCHS_CLF, batch_size=BATCH_SIZE,
        model_name="catphishing_classifier"
    )

    return catphish_model, catphish_history, X_syn, y_syn


# ─────────────────────────────────────────────────────────────
# BASELINE: Train on REAL data (federated simulation)
# ─────────────────────────────────────────────────────────────

def run_baseline_pipeline(centers):
    print("\n" + "█" * 60)
    print("  📊 Baseline: Training on Real (Pooled) Data")
    print("█" * 60)

    # Pool all centers' real data (simulates federated learning outcome)
    X_all = np.concatenate([c["X_train"] for c in centers.values()])
    y_all = np.concatenate([c["y_train"] for c in centers.values()])

    X_tr, X_v, y_tr, y_v = train_test_split(
        X_all, y_all, test_size=0.2, random_state=42, stratify=y_all)

    baseline_model, baseline_history = train_classifier(
        X_tr, y_tr, X_v, y_v,
        img_size=IMG_SIZE, num_classes=NUM_CLASSES,
        epochs=EPOCHS_CLF, batch_size=BATCH_SIZE,
        model_name="baseline_classifier"
    )
    return baseline_model, baseline_history


# ─────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────

def evaluate_models(catphish_model, baseline_model, centers):
    print("\n" + "█" * 60)
    print("  📈 Evaluation: CATphishing vs Baseline")
    print("█" * 60)

    # Use center 0's validation set as held-out test
    X_test = np.concatenate([c["X_val"] for c in centers.values()])
    y_test = np.concatenate([c["y_val"] for c in centers.values()])

    results = {}
    for name, model in [("CATphishing", catphish_model),
                         ("Baseline", baseline_model)]:
        y_pred_prob = model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_pred_prob, axis=1)

        acc = np.mean(y_pred == y_test)
        try:
            auc = roc_auc_score(y_test, y_pred_prob[:, 1])
        except Exception:
            auc = float("nan")

        results[name] = {
            "accuracy": acc,
            "auc": auc,
            "y_pred": y_pred,
            "y_pred_prob": y_pred_prob
        }

        print(f"\n  ── {name} ──")
        print(f"  Accuracy : {acc*100:.2f}%")
        print(f"  AUC-ROC  : {auc:.4f}")
        print(classification_report(y_test, y_pred,
              target_names=["Healthy", "Tumor"]))

    return results, X_test, y_test


# ─────────────────────────────────────────────────────────────
# VISUALIZATIONS
# ─────────────────────────────────────────────────────────────

def plot_results(catphish_history, baseline_history,
                 results, X_syn, centers):
    fig = plt.figure(figsize=(20, 14))
    fig.patch.set_facecolor("#0f1117")
    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.35)

    c_acc = "#00d4aa"
    c_base = "#ff6b6b"
    c_bg = "#1a1d27"
    c_text = "#e8e8e8"

    def ax_style(ax, title):
        ax.set_facecolor(c_bg)
        ax.tick_params(colors=c_text, labelsize=8)
        ax.set_title(title, color=c_text, fontsize=10, fontweight="bold", pad=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333")

    # ── 1. Training Accuracy Curves ─────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(catphish_history.history["val_accuracy"],
             color=c_acc, lw=2, label="CATphishing (Synthetic)")
    ax1.plot(baseline_history.history["val_accuracy"],
             color=c_base, lw=2, linestyle="--", label="Baseline (Real)")
    ax1.set_xlabel("Epoch", color=c_text, fontsize=8)
    ax1.set_ylabel("Val Accuracy", color=c_text, fontsize=8)
    ax_style(ax1, "Validation Accuracy: CATphishing vs Baseline")
    ax1.legend(facecolor=c_bg, labelcolor=c_text, fontsize=8)

    # ── 2. Training Loss Curves ─────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2:])
    ax2.plot(catphish_history.history["val_loss"],
             color=c_acc, lw=2, label="CATphishing")
    ax2.plot(baseline_history.history["val_loss"],
             color=c_base, lw=2, linestyle="--", label="Baseline")
    ax2.set_xlabel("Epoch", color=c_text, fontsize=8)
    ax2.set_ylabel("Val Loss", color=c_text, fontsize=8)
    ax_style(ax2, "Validation Loss")
    ax2.legend(facecolor=c_bg, labelcolor=c_text, fontsize=8)

    # ── 3. Bar Chart: Final Metrics ─────────────────────────
    ax3 = fig.add_subplot(gs[1, :2])
    metrics = ["Accuracy", "AUC-ROC"]
    cat_vals = [results["CATphishing"]["accuracy"],
                results["CATphishing"]["auc"]]
    base_vals = [results["Baseline"]["accuracy"],
                 results["Baseline"]["auc"]]
    x = np.arange(len(metrics))
    w = 0.3
    bars1 = ax3.bar(x - w/2, cat_vals, w, color=c_acc, label="CATphishing")
    bars2 = ax3.bar(x + w/2, base_vals, w, color=c_base, label="Baseline")
    ax3.set_xticks(x)
    ax3.set_xticklabels(metrics, color=c_text)
    ax3.set_ylim(0, 1.1)
    for bar in list(bars1) + list(bars2):
        ax3.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.02,
                 f"{bar.get_height():.3f}",
                 ha="center", color=c_text, fontsize=8)
    ax_style(ax3, "Final Performance Metrics")
    ax3.legend(facecolor=c_bg, labelcolor=c_text, fontsize=8)

    # ── 4. Sample Synthetic MRI Images ─────────────────────
    ax_titles = [f"Synthetic #{i+1}" for i in range(8)]
    idxs = np.random.choice(len(X_syn), 8, replace=False)
    for i, idx in enumerate(idxs):
        r, col = 1 + i // 4, (i % 4)
        if i < 4:
            ax = fig.add_subplot(gs[1, 2 + i % 2] if i < 2
                                 else gs[1, 2 + i % 2])
        ax = fig.add_subplot(gs[1 + i // 4, 2 + i % 2])
        ax.imshow(X_syn[idx, :, :, 0], cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
        ax.set_facecolor(c_bg)
        ax.set_title(f"Synth #{idx}", color=c_text, fontsize=7)

    # ── 5. Real vs Synthetic MRI Comparison ─────────────────
    real_imgs = centers[0]["X_val"]
    for i in range(4):
        ax_r = fig.add_subplot(gs[2, i])
        if i < 2:
            ax_r.imshow(real_imgs[i, :, :, 0], cmap="gray")
            ax_r.set_title(f"Real MRI #{i+1}", color=c_text, fontsize=8)
        else:
            ax_r.imshow(X_syn[i, :, :, 0], cmap="gray")
            ax_r.set_title(f"Synthetic #{i-1}", color=c_acc, fontsize=8)
        ax_r.axis("off")
        ax_r.set_facecolor(c_bg)

    fig.suptitle("CATphishing: Privacy-Preserving MRI Synthesis\n"
                 "Synthetic Data vs Real Data Training Comparison",
                 color=c_text, fontsize=14, fontweight="bold", y=0.98)

    plt.savefig("catphishing_results.png", dpi=150,
                bbox_inches="tight", facecolor=fig.get_facecolor())
    print("\n  📊 Results plot saved: catphishing_results.png")
    plt.close()


# ─────────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "═" * 60)
    print("  CATphishing: Privacy-Preserving Medical Image Synthesis")
    print("═" * 60)

    # Load multi-center data
    centers = load_all_centers()

    # Run CATphishing pipeline
    catphish_model, catphish_history, X_syn, y_syn = \
        run_catphishing_pipeline(centers)

    # Run baseline for comparison
    baseline_model, baseline_history = run_baseline_pipeline(centers)

    # Evaluate both
    results, X_test, y_test = evaluate_models(
        catphish_model, baseline_model, centers)

    # Plot everything
    plot_results(catphish_history, baseline_history,
                 results, X_syn, centers)

    # ── Summary ─────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  FINAL SUMMARY")
    print("═" * 60)
    cat_acc = results["CATphishing"]["accuracy"]
    base_acc = results["Baseline"]["accuracy"]
    diff = (cat_acc - base_acc) * 100
    print(f"  CATphishing Accuracy : {cat_acc*100:.2f}%")
    print(f"  Baseline Accuracy    : {base_acc*100:.2f}%")
    print(f"  Difference           : {diff:+.2f}%")
    print(f"\n  🔒 Privacy benefit: NO real MRI data was shared!")
    print(f"  📊 Only synthetic images were pooled centrally.")
    print("═" * 60)
    print("\n✅ CATphishing pipeline complete!\n")
