import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import CLASS_NAMES, IMG_SIZE, MODELS_DIR, RESULTS_DIR, SPLITS_DIR
from src.gradcam import GradCAM, overlay_gradcam
from src.models import build_model, get_target_conv_layer
from src.preprocessing import preprocess_pil_image, resolve_clean_image_path

DISPLAY_NAMES = {
    "custom_cnn_rgb": "Custom CNN (RGB)",
    "custom_cnn_clahe": "Custom CNN (CLAHE)",
    "mobilenet_v2_rgb": "MobileNetV2 (RGB)",
    "mobilenet_v2_clahe": "MobileNetV2 (CLAHE)",
}


def plot_training_curves(exp_names: list[str], output_path: Path):
    fig, axes = plt.subplots(len(exp_names), 2, figsize=(10.5, 3.2 * len(exp_names)), dpi=150)
    if len(exp_names) == 1:
        axes = np.array([axes])

    for idx, name in enumerate(exp_names):
        with (RESULTS_DIR / f"history_{name}.json").open("r", encoding="utf-8") as f:
            hist = json.load(f)
        epochs = np.arange(1, len(hist["train_loss"]) + 1)

        ax_acc = axes[idx, 0]
        ax_acc.plot(epochs, hist["train_acc"], label="Training Accuracy", color="#0F5C4D", linewidth=2)
        ax_acc.plot(epochs, hist["val_acc"], label="Validation Accuracy", color="#D97706", linewidth=2, linestyle="--")
        ax_acc.set_title(f"{DISPLAY_NAMES.get(name, name)} | Accuracy", fontsize=10)
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Accuracy")
        ax_acc.set_ylim(0.0, 1.05)
        ax_acc.grid(True, linestyle="--", alpha=0.35)
        ax_acc.spines["top"].set_visible(False)
        ax_acc.spines["right"].set_visible(False)
        ax_acc.legend(frameon=False, fontsize=8.5)

        ax_loss = axes[idx, 1]
        ax_loss.plot(epochs, hist["train_loss"], label="Training Loss", color="#1B2430", linewidth=2)
        ax_loss.plot(epochs, hist["val_loss"], label="Validation Loss", color="#9E2A2B", linewidth=2, linestyle="--")
        ax_loss.set_title(f"{DISPLAY_NAMES.get(name, name)} | Loss", fontsize=10)
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Cross-Entropy Loss")
        ax_loss.grid(True, linestyle="--", alpha=0.35)
        ax_loss.spines["top"].set_visible(False)
        ax_loss.spines["right"].set_visible(False)
        ax_loss.legend(frameon=False, fontsize=8.5)

    fig.suptitle("Grafik Training dan Validation Accuracy & Loss (Group-Aware Holdout)", fontsize=12, y=0.998)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(results: dict, mode: str, output_path: Path):
    exp_names = list(results["holdout"].keys())
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 8.2), dpi=150)

    for ax, name in zip(axes.ravel(), exp_names):
        if mode == "holdout":
            m = results["holdout"][name]["test_metrics"]
            subtitle = f"Holdout Test (n=35) | F1={m['f1_macro']:.2f}"
        else:
            m = results["group_cv_4fold"][name]["pooled_oof"]
            subtitle = f"4-Fold Group CV (n=200) | F1={m['f1_macro']:.2f}"

        cm = confusion_matrix(m["y_true"], m["y_pred"], labels=[0, 1])
        ax.imshow(cm, cmap="Blues", vmin=0)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(CLASS_NAMES)
        ax.set_yticklabels(CLASS_NAMES)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Label Sebenarnya")
        ax.set_title(f"{DISPLAY_NAMES.get(name, name)}\n{subtitle}", fontsize=9.5)

        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > thresh else "#1B2430"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=13, fontweight="bold")

    title = (
        "Confusion Matrix pada Data Test Holdout (30 Asli, 5 Palsu)"
        if mode == "holdout"
        else "Confusion Matrix Gabungan 4-Fold Group CV (180 Asli, 20 Palsu)"
    )
    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(results: dict, output_path: Path):
    exp_names = list(results["holdout"].keys())
    labels = [DISPLAY_NAMES.get(n, n) for n in exp_names]
    has_cv = results.get("group_cv_4fold") is not None

    if has_cv:
        accs = [results["group_cv_4fold"][n]["pooled_oof"]["accuracy"] * 100 for n in exp_names]
        f1s = [results["group_cv_4fold"][n]["pooled_oof"]["f1_macro"] * 100 for n in exp_names]
        rec_palsu = [results["group_cv_4fold"][n]["pooled_oof"]["recall_palsu"] * 100 for n in exp_names]
        title = "Perbandingan Performa 4 Konfigurasi Model pada 4-Fold Group CV (n=200)"
    else:
        accs = [results["holdout"][n]["test_metrics"]["accuracy"] * 100 for n in exp_names]
        f1s = [results["holdout"][n]["test_metrics"]["f1_macro"] * 100 for n in exp_names]
        rec_palsu = [results["holdout"][n]["test_metrics"]["recall_palsu"] * 100 for n in exp_names]
        title = "Perbandingan Performa 4 Konfigurasi Model pada Holdout Test (n=35)"

    x = np.arange(len(exp_names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=150)
    b1 = ax.bar(x - w, accs, w, label="Accuracy (%)", color="#1B2430")
    b2 = ax.bar(x, f1s, w, label="Macro F1 (%)", color="#0F5C4D")
    b3 = ax.bar(x + w, rec_palsu, w, label="Recall Kelas Palsu (%)", color="#D97706")

    for bars in [b1, b2, b3]:
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Skor (%)")
    ax.set_ylim(0, 114)
    ax.set_title(title, fontsize=11, pad=10)
    ax.legend(frameon=False, loc="upper right", ncol=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_gradcam_examples(best_ckpt_path: Path, df_splits: pd.DataFrame, output_path: Path):
    ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    arch = ckpt["arch"]
    use_clahe = ckpt["use_clahe"]
    model = build_model(arch=arch, num_classes=len(CLASS_NAMES), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    target_layer = get_target_conv_layer(model, arch)
    cam_engine = GradCAM(model, target_layer)

    test_df = df_splits[df_splits["split"] == "test"].reset_index(drop=True)
    asli_samples = test_df[test_df["class_name"] == "Asli"].drop_duplicates("group_id").head(2)
    palsu_samples = test_df[test_df["class_name"] == "Palsu"].head(2)
    picked = pd.concat([asli_samples, palsu_samples], ignore_index=True)

    fig, axes = plt.subplots(len(picked), 2, figsize=(7.5, 3.0 * len(picked)), dpi=150)
    try:
        for idx, row in picked.iterrows():
            with Image.open(resolve_clean_image_path(row)) as img:
                tensor, vis_rgb = preprocess_pil_image(img, use_clahe=use_clahe, img_size=IMG_SIZE)
            heatmap, pred_idx, probs = cam_engine.generate(tensor)
            overlay = overlay_gradcam(vis_rgb, heatmap, alpha=0.42)
            pred_label = CLASS_NAMES[pred_idx]
            conf = probs[pred_idx] * 100.0

            axes[idx, 0].imshow(vis_rgb)
            axes[idx, 0].set_title(
                f"Input ({'CLAHE' if use_clahe else 'RGB'}) | Aktual: {row['class_name']} ({row['denomination']})",
                fontsize=8.5,
            )
            axes[idx, 0].axis("off")

            axes[idx, 1].imshow(overlay)
            axes[idx, 1].set_title(
                f"Grad-CAM | Prediksi: {pred_label} ({conf:.1f}%)",
                fontsize=8.5,
            )
            axes[idx, 1].axis("off")
    finally:
        cam_engine.remove_hooks()

    fig.suptitle(
        f"Visualisasi Area Fokus Model (Grad-CAM) | {DISPLAY_NAMES.get(ckpt['experiment_name'], ckpt['experiment_name'])}",
        fontsize=11,
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def export_summary_table(results: dict, output_csv: Path):
    rows = []
    for name, h in results["holdout"].items():
        tm = h["test_metrics"]
        vm = h["val_metrics"]
        row = {
            "model": DISPLAY_NAMES.get(name, name),
            "arch": h["arch"],
            "use_clahe": h["use_clahe"],
            "total_params": h["total_params"],
            "best_epoch": h["best_epoch"],
            "train_time_sec": h["train_time_sec"],
            "val_acc": vm["accuracy"],
            "val_f1_macro": vm["f1_macro"],
            "test_acc": tm["accuracy"],
            "test_precision_macro": tm["precision_macro"],
            "test_recall_macro": tm["recall_macro"],
            "test_f1_macro": tm["f1_macro"],
            "test_recall_palsu": tm["recall_palsu"],
            "test_roc_auc": tm["roc_auc"],
        }
        if results.get("group_cv_4fold"):
            cv = results["group_cv_4fold"][name]["pooled_oof"]
            row.update(
                {
                    "cv4_acc": cv["accuracy"],
                    "cv4_precision_macro": cv["precision_macro"],
                    "cv4_recall_macro": cv["recall_macro"],
                    "cv4_f1_macro": cv["f1_macro"],
                    "cv4_precision_palsu": cv["precision_palsu"],
                    "cv4_recall_palsu": cv["recall_palsu"],
                    "cv4_f1_palsu": cv["f1_palsu"],
                    "cv4_roc_auc": cv["roc_auc"],
                }
            )
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    return df


def main():
    with (RESULTS_DIR / "experiment_results.json").open("r", encoding="utf-8") as f:
        results = json.load(f)
    df_splits = pd.read_csv(SPLITS_DIR / "dataset_splits.csv")

    exp_names = list(results["holdout"].keys())
    plot_training_curves(exp_names, RESULTS_DIR / "eval_training_curves.png")
    plot_confusion_matrices(results, mode="holdout", output_path=RESULTS_DIR / "eval_cm_holdout.png")
    if results.get("group_cv_4fold"):
        plot_confusion_matrices(results, mode="cv", output_path=RESULTS_DIR / "eval_cm_cv4.png")
    plot_model_comparison(results, RESULTS_DIR / "eval_model_comparison.png")
    plot_gradcam_examples(MODELS_DIR / "best_model.pt", df_splits, RESULTS_DIR / "eval_gradcam_samples.png")
    df_summary = export_summary_table(results, RESULTS_DIR / "experiment_summary.csv")
    print(df_summary.to_string(index=False))


if __name__ == "__main__":
    main()
