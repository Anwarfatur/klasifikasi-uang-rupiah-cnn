import hashlib
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.config import (
    CLEAN_DATA_DIR,
    FOLDER_TO_CLASS,
    FOLDER_TO_DENOM,
    RAW_DATASET_DIR,
    RESULTS_DIR,
    SEED,
    SPLITS_DIR,
)


def compute_md5(file_path: Path) -> str:
    hasher = hashlib.md5()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def extract_base_stem(filename: str) -> str:
    stem = Path(filename).stem
    return re.sub(r"\s*-\s*Copy(\s*\(\d+\))?$", "", stem, flags=re.IGNORECASE).strip()


def normalize_group_id(folder_name: str, base_stem: str) -> str:
    raw_group = base_stem.split(".")[0]
    # Raw folder "50 P" has filename typo "50_3.5" belonging to sheet 50P_3.
    if folder_name == "50 P" and raw_group == "50_3":
        return "50P_3"
    # Raw folder "100" has filename typo "100_22" (missing dot for 100_2.2) belonging to sheet 100_2.
    if folder_name == "100" and raw_group == "100_22":
        return "100_2"
    return raw_group


def audit_and_clean_dataset() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if not RAW_DATASET_DIR.exists():
        raise FileNotFoundError(f"Dataset directory not found: {RAW_DATASET_DIR}")

    records = []
    seen_hashes: dict[str, str] = {}

    for folder_name in sorted(FOLDER_TO_CLASS.keys()):
        folder_path = RAW_DATASET_DIR / folder_name
        if not folder_path.is_dir():
            raise FileNotFoundError(f"Expected class subfolder missing: {folder_path}")

        files = sorted(folder_path.iterdir(), key=lambda p: ("copy" in p.name.lower(), p.name))
        for file_path in files:
            if not file_path.is_file():
                continue

            md5 = compute_md5(file_path)
            is_duplicate = md5 in seen_hashes
            representative = seen_hashes.get(md5, f"{folder_name}/{file_path.name}")
            if not is_duplicate:
                seen_hashes[md5] = representative

            try:
                with Image.open(file_path) as img:
                    width, height = img.size
                    mode = img.mode
                    fmt = img.format
                    corrupt = False
            except Exception:
                width, height, mode, fmt, corrupt = 0, 0, "INVALID", "INVALID", True

            base_stem = extract_base_stem(file_path.name)
            group_id = normalize_group_id(folder_name, base_stem)
            records.append(
                {
                    "raw_folder": folder_name,
                    "raw_filename": file_path.name,
                    "raw_path": str(file_path),
                    "class_name": FOLDER_TO_CLASS[folder_name],
                    "denomination": FOLDER_TO_DENOM[folder_name],
                    "base_stem": base_stem,
                    "group_id": group_id,
                    "md5": md5,
                    "is_duplicate": is_duplicate,
                    "duplicate_of": representative if is_duplicate else "",
                    "width": width,
                    "height": height,
                    "mode": mode,
                    "format": fmt,
                    "is_corrupt": corrupt,
                    "file_size_kb": round(file_path.stat().st_size / 1024.0, 2),
                }
            )

    df_raw = pd.DataFrame(records)
    df_clean = df_raw[(~df_raw["is_duplicate"]) & (~df_raw["is_corrupt"])].copy().reset_index(drop=True)

    CLEAN_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for class_name in ["Asli", "Palsu"]:
        class_dir = CLEAN_DATA_DIR / class_name
        if class_dir.exists():
            shutil.rmtree(class_dir)
        class_dir.mkdir(parents=True, exist_ok=True)

    clean_paths = []
    used_names: dict[str, int] = defaultdict(int)
    for _, row in df_clean.iterrows():
        suffix = Path(row["raw_filename"]).suffix.lower()
        clean_base = f"{row['raw_folder'].replace(' ', '_')}_{row['base_stem']}"
        used_names[clean_base] += 1
        if used_names[clean_base] > 1:
            clean_filename = f"{clean_base}_{used_names[clean_base]}{suffix}"
        else:
            clean_filename = f"{clean_base}{suffix}"

        dest_path = CLEAN_DATA_DIR / row["class_name"] / clean_filename
        shutil.copy2(row["raw_path"], dest_path)
        clean_paths.append(str(dest_path))

    df_clean["clean_path"] = clean_paths
    df_clean["clean_filename"] = [Path(p).name for p in clean_paths]

    df_raw.to_csv(CLEAN_DATA_DIR / "metadata_all_raw.csv", index=False)
    df_clean.to_csv(CLEAN_DATA_DIR / "metadata_clean.csv", index=False)

    folder_summary = {}
    for folder_name in sorted(FOLDER_TO_CLASS.keys()):
        sub_raw = df_raw[df_raw["raw_folder"] == folder_name]
        sub_clean = df_clean[df_clean["raw_folder"] == folder_name]
        folder_summary[folder_name] = {
            "class_name": FOLDER_TO_CLASS[folder_name],
            "denomination": FOLDER_TO_DENOM[folder_name],
            "raw_count": int(len(sub_raw)),
            "unique_count": int(len(sub_clean)),
            "duplicate_count": int(sub_raw["is_duplicate"].sum()),
            "corrupt_count": int(sub_raw["is_corrupt"].sum()),
            "unique_groups": sorted(sub_clean["group_id"].unique().tolist()),
            "num_groups": int(sub_clean["group_id"].nunique()),
        }

    summary = {
        "raw_total": int(len(df_raw)),
        "clean_total": int(len(df_clean)),
        "duplicate_total": int(df_raw["is_duplicate"].sum()),
        "corrupt_total": int(df_raw["is_corrupt"].sum()),
        "class_counts_raw": df_raw["class_name"].value_counts().to_dict(),
        "class_counts_clean": df_clean["class_name"].value_counts().to_dict(),
        "resolution_min": [int(df_clean["width"].min()), int(df_clean["height"].min())],
        "resolution_max": [int(df_clean["width"].max()), int(df_clean["height"].max())],
        "resolution_median": [int(df_clean["width"].median()), int(df_clean["height"].median())],
        "modes": df_clean["mode"].value_counts().to_dict(),
        "folders": folder_summary,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "audit_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return df_raw, df_clean, summary


def create_group_aware_splits(df_clean: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    df = df_clean.copy()
    df["split"] = ""
    df["cv_fold"] = -1

    # Assign 4 Palsu groups deterministically so train sees both denominations and both banknote sides
    # (100P_2/50P_1 are back-side watermark crops; 100P_3/50P_3 are front-side watermark crops).
    palsu_split_map = {
        "100P_2": "train",
        "50P_3": "train",
        "100P_3": "val",
        "50P_1": "test",
    }
    palsu_fold_map = {
        "100P_2": 0,
        "100P_3": 1,
        "50P_1": 2,
        "50P_3": 3,
    }

    for grp, split_name in palsu_split_map.items():
        mask = (df["class_name"] == "Palsu") & (df["group_id"] == grp)
        df.loc[mask, "split"] = split_name
        df.loc[mask, "cv_fold"] = palsu_fold_map[grp]

    # Split Asli groups per denomination into ~67% train, ~16.5% val, ~16.5% test, plus 4 balanced CV folds.
    for folder_name in ["100", "50"]:
        groups = sorted(df.loc[df["raw_folder"] == folder_name, "group_id"].unique().tolist())
        shuffled = list(rng.permutation(groups))
        n = len(shuffled)
        n_test = 3
        n_val = 3
        test_groups = set(shuffled[:n_test])
        val_groups = set(shuffled[n_test : n_test + n_val])
        train_groups = set(shuffled[n_test + n_val :])

        for grp in train_groups:
            df.loc[(df["raw_folder"] == folder_name) & (df["group_id"] == grp), "split"] = "train"
        for grp in val_groups:
            df.loc[(df["raw_folder"] == folder_name) & (df["group_id"] == grp), "split"] = "val"
        for grp in test_groups:
            df.loc[(df["raw_folder"] == folder_name) & (df["group_id"] == grp), "split"] = "test"

        for idx, grp in enumerate(shuffled):
            df.loc[(df["raw_folder"] == folder_name) & (df["group_id"] == grp), "cv_fold"] = idx % 4

    assert (df["split"] != "").all(), "Some samples were not assigned to a split."
    assert (df["cv_fold"] >= 0).all(), "Some samples were not assigned to a CV fold."

    # Verify zero group overlap across train, val, and test.
    train_g = set(df.loc[df["split"] == "train", "group_id"])
    val_g = set(df.loc[df["split"] == "val", "group_id"])
    test_g = set(df.loc[df["split"] == "test", "group_id"])
    assert train_g.isdisjoint(val_g), "Group leakage between train and val."
    assert train_g.isdisjoint(test_g), "Group leakage between train and test."
    assert val_g.isdisjoint(test_g), "Group leakage between val and test."

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(SPLITS_DIR / "dataset_splits.csv", index=False)

    split_summary = {}
    for split_name in ["train", "val", "test"]:
        sub = df[df["split"] == split_name]
        split_summary[split_name] = {
            "total": int(len(sub)),
            "Asli": int((sub["class_name"] == "Asli").sum()),
            "Palsu": int((sub["class_name"] == "Palsu").sum()),
            "num_groups": int(sub["group_id"].nunique()),
            "palsu_groups": sorted(sub.loc[sub["class_name"] == "Palsu", "group_id"].unique().tolist()),
        }

    fold_summary = {}
    for fold in range(4):
        sub = df[df["cv_fold"] == fold]
        fold_summary[f"fold_{fold}"] = {
            "total": int(len(sub)),
            "Asli": int((sub["class_name"] == "Asli").sum()),
            "Palsu": int((sub["class_name"] == "Palsu").sum()),
            "palsu_groups": sorted(sub.loc[sub["class_name"] == "Palsu", "group_id"].unique().tolist()),
        }

    with (RESULTS_DIR / "split_summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {"holdout_splits": split_summary, "cv_folds": fold_summary},
            f,
            indent=2,
            ensure_ascii=False,
        )

    return df


if __name__ == "__main__":
    df_raw, df_clean, summary = audit_and_clean_dataset()
    df_splits = create_group_aware_splits(df_clean)
    print(f"Raw total: {summary['raw_total']} | Clean unique: {summary['clean_total']} | Duplicates removed: {summary['duplicate_total']}")
    print("Clean class counts:", summary["class_counts_clean"])
    print("\nHoldout split distribution:")
    print(df_splits.groupby(["split", "class_name"]).size().unstack(fill_value=0))
    print("\n4-Fold Group CV distribution:")
    print(df_splits.groupby(["cv_fold", "class_name"]).size().unstack(fill_value=0))
