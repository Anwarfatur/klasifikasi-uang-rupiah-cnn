from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
RAW_DATASET_DIR = WORKSPACE_ROOT / "DATASET" / "archive" / "MONEY"

CLEAN_DATA_DIR = PROJECT_ROOT / "data" / "clean"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

SEED = 42
IMG_SIZE = 224

CLASS_NAMES = ["Asli", "Palsu"]
CLASS_TO_IDX = {"Asli": 0, "Palsu": 1}
IDX_TO_CLASS = {0: "Asli", 1: "Palsu"}

FOLDER_TO_CLASS = {
    "100": "Asli",
    "50": "Asli",
    "100 P": "Palsu",
    "50 P": "Palsu",
}

FOLDER_TO_DENOM = {
    "100": "Rp 100.000",
    "50": "Rp 50.000",
    "100 P": "Rp 100.000",
    "50 P": "Rp 50.000",
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
