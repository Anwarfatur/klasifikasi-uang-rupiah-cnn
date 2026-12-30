import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import CLEAN_DATA_DIR, RESULTS_DIR, SPLITS_DIR
from src.preprocessing import apply_clahe_rgb, resolve_clean_image_path


def plot_duplicate_audit(summary: dict, output_path: Path):
    folders = ["100", "50", "100 P", "50 P"]
    labels = ["Rp 100.000\nAsli (100)", "Rp 50.000\nAsli (50)", "Rp 100.000\nPalsu (100 P)", "Rp 50.000\nPalsu (50 P)"]
    unique_counts = [summary["folders"][f]["unique_count"] for f in folders]
    dup_counts = [summary["folders"][f]["duplicate_count"] for f in folders]

    x = np.arange(len(folders))
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=150)
    b1 = ax.bar(x, unique_counts, width=0.55, color="#0F5C4D", label="Citra Unik (Dipertahankan)")
    b2 = ax.bar(x, dup_counts, width=0.55, bottom=unique_counts, color="#C85A53", label="Duplikat Identik MD5 (Dihapus)")

    for idx, (u, d) in enumerate(zip(unique_counts, dup_counts)):
        ax.text(idx, u / 2, f"{u}", ha="center", va="center", color="white", fontweight="bold", fontsize=10)
        if d > 0:
            ax.text(idx, u + d / 2, f"{d} duplikat", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        ax.text(idx, u + d + 2.5, f"Total: {u + d}", ha="center", va="bottom", color="#1B2430", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Jumlah File Citra")
    ax.set_ylim(0, 116)
    ax.set_title("Audit Duplikasi Dataset Money2 Berdasarkan Hash MD5 (Total 360 -> 200 Unik)", fontsize=11, pad=12)
    ax.legend(frameon=False, loc="upper center", ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_sample_grid(df_clean: pd.DataFrame, output_path: Path):
    folders = ["100", "50", "100 P", "50 P"]
    titles = ["100 (Asli)", "50 (Asli)", "100 P (Palsu)", "50 P (Palsu)"]

    fig, axes = plt.subplots(4, 3, figsize=(9.5, 11.5), dpi=150)
    for row_idx, (folder, title) in enumerate(zip(folders, titles)):
        sub = df_clean[df_clean["raw_folder"] == folder]
        # Pick samples from distinct groups where possible so visual diversity is accurate.
        picked = sub.drop_duplicates(subset=["group_id"]).head(3)
        if len(picked) < 3:
            extra = sub.loc[~sub.index.isin(picked.index)].head(3 - len(picked))
            picked = pd.concat([picked, extra], ignore_index=True)

        for col_idx in range(3):
            ax = axes[row_idx, col_idx]
            row = picked.iloc[col_idx]
            with Image.open(resolve_clean_image_path(row)) as img:
                rgb = np.array(img.convert("RGB"))
                rgb = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
            ax.imshow(rgb)
            ax.set_title(f"{title} | {row['group_id']}", fontsize=8.5)
            ax.axis("off")

    fig.suptitle("Sampel Citra Area Watermark Dataset Money2 (Setelah Deduplikasi)", fontsize=12, y=0.995)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_clahe_comparison(df_clean: pd.DataFrame, output_path: Path):
    folders = ["100", "100 P", "50", "50 P"]
    labels = ["Rp 100.000 Asli", "Rp 100.000 Palsu", "Rp 50.000 Asli", "Rp 50.000 Palsu"]

    fig, axes = plt.subplots(4, 3, figsize=(10.5, 11.5), dpi=150)
    for idx, (folder, label) in enumerate(zip(folders, labels)):
        row = df_clean[df_clean["raw_folder"] == folder].iloc[0]
        with Image.open(resolve_clean_image_path(row)) as img:
            orig = cv2.resize(np.array(img.convert("RGB")), (256, 256), interpolation=cv2.INTER_AREA)
        enhanced = apply_clahe_rgb(orig)

        axes[idx, 0].imshow(orig)
        axes[idx, 0].set_title(f"{label} (RGB Asli)", fontsize=9)
        axes[idx, 0].axis("off")

        axes[idx, 1].imshow(enhanced)
        axes[idx, 1].set_title(f"{label} (CLAHE LAB)", fontsize=9)
        axes[idx, 1].axis("off")

        orig_gray = cv2.cvtColor(orig, cv2.COLOR_RGB2GRAY)
        enh_gray = cv2.cvtColor(enhanced, cv2.COLOR_RGB2GRAY)
        axes[idx, 2].hist(orig_gray.ravel(), bins=32, range=(0, 256), alpha=0.55, color="#4A5568", label="RGB Asli")
        axes[idx, 2].hist(enh_gray.ravel(), bins=32, range=(0, 256), alpha=0.55, color="#0F5C4D", label="CLAHE")
        axes[idx, 2].set_title("Distribusi Intensitas Luminance", fontsize=8.5)
        axes[idx, 2].set_xlim(0, 255)
        axes[idx, 2].grid(axis="y", linestyle="--", alpha=0.3)
        axes[idx, 2].spines["top"].set_visible(False)
        axes[idx, 2].spines["right"].set_visible(False)
        if idx == 0:
            axes[idx, 2].legend(frameon=False, fontsize=8)

    fig.suptitle("Perbandingan Citra RGB Asli vs Preprocessing CLAHE (LAB Color Space)", fontsize=12, y=0.995)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_split_distribution(df_splits: pd.DataFrame, output_path: Path):
    counts = df_splits.groupby(["split", "class_name"]).size().unstack(fill_value=0).reindex(["train", "val", "test"])
    x = np.arange(len(counts))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=150)
    r1 = ax.bar(x - width / 2, counts["Asli"], width, color="#0F5C4D", label="Asli")
    r2 = ax.bar(x + width / 2, counts["Palsu"], width, color="#9E2A2B", label="Palsu")

    for bars in [r1, r2]:
        for bar in bars:
            val = int(bar.get_height())
            ax.text(bar.get_x() + bar.get_width() / 2, val + 2, str(val), ha="center", va="bottom", fontsize=9.5)

    ax.set_xticks(x)
    ax.set_xticklabels(["Train", "Validation", "Test"], fontsize=10)
    ax.set_ylabel("Jumlah Citra Unik")
    ax.set_ylim(0, max(counts["Asli"].max(), counts["Palsu"].max()) + 20)
    ax.set_title("Pembagian Dataset Group-Aware (Bebas Kebocoran Lembar Uang)", fontsize=11, pad=10)
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main():
    with (RESULTS_DIR / "audit_summary.json").open("r", encoding="utf-8") as f:
        summary = json.load(f)
    df_clean = pd.read_csv(CLEAN_DATA_DIR / "metadata_clean.csv")
    df_splits = pd.read_csv(SPLITS_DIR / "dataset_splits.csv")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_duplicate_audit(summary, RESULTS_DIR / "eda_duplicate_audit.png")
    plot_sample_grid(df_clean, RESULTS_DIR / "eda_sample_grid.png")
    plot_clahe_comparison(df_clean, RESULTS_DIR / "eda_clahe_comparison.png")
    plot_split_distribution(df_splits, RESULTS_DIR / "eda_split_distribution.png")
    print("EDA plots saved to:", RESULTS_DIR)


if __name__ == "__main__":
    main()
