import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader

from src.config import CLASS_NAMES, IMG_SIZE, MODELS_DIR, RESULTS_DIR, SEED, SPLITS_DIR
from src.models import build_model, count_parameters
from src.preprocessing import RupiahWatermarkDataset, make_balanced_sampler

EXPERIMENTS = [
    {"name": "custom_cnn_rgb", "arch": "custom_cnn", "use_clahe": False, "lr": 1e-3, "epochs": 24, "patience": 8, "batch_size": 16, "epoch_samples": 256},
    {"name": "custom_cnn_clahe", "arch": "custom_cnn", "use_clahe": True, "lr": 1e-3, "epochs": 24, "patience": 8, "batch_size": 16, "epoch_samples": 256},
    {"name": "mobilenet_v2_rgb", "arch": "mobilenet_v2", "use_clahe": False, "lr": 3e-4, "epochs": 14, "patience": 5, "batch_size": 32, "epoch_samples": 192},
    {"name": "mobilenet_v2_clahe", "arch": "mobilenet_v2", "use_clahe": True, "lr": 3e-4, "epochs": 14, "patience": 5, "batch_size": 32, "epoch_samples": 192},
]

# Mild minority-class weight on top of balanced sampling to guard against counterfeit false negatives.
ARCH_CLASS_WEIGHTS = {
    "custom_cnn": [1.0, 1.25],
    "mobilenet_v2": [1.0, 1.35],
}


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_loader(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> dict:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_labels = []
    all_preds = []
    all_probs_palsu = []
    per_class_losses = {0: [], 1: []}

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            sample_losses = F.cross_entropy(logits, labels, reduction="none")
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            bs = labels.size(0)
            total_loss += float(loss.item()) * bs
            total_samples += bs
            labels_np = labels.cpu().numpy()
            losses_np = sample_losses.cpu().numpy()
            for y_i, l_i in zip(labels_np, losses_np):
                per_class_losses[int(y_i)].append(float(l_i))

            all_labels.extend(labels_np.tolist())
            all_preds.extend(preds.cpu().numpy().tolist())
            all_probs_palsu.extend(probs[:, 1].cpu().numpy().tolist())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs_palsu)

    mean_loss_asli = float(np.mean(per_class_losses[0])) if per_class_losses[0] else 0.0
    mean_loss_palsu = float(np.mean(per_class_losses[1])) if per_class_losses[1] else 0.0
    balanced_loss = 0.5 * (mean_loss_asli + mean_loss_palsu)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    metrics = {
        "loss": round(total_loss / max(total_samples, 1), 4),
        "balanced_loss": round(balanced_loss, 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "precision_palsu": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall_palsu": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_palsu": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4) if len(np.unique(y_true)) > 1 else None,
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
        "y_true": all_labels,
        "y_pred": all_preds,
        "y_prob_palsu": [round(float(p), 6) for p in all_probs_palsu],
    }
    return metrics


def _freeze_inactive_bn(model: nn.Module) -> None:
    """Keep BatchNorm running stats frozen for any backbone block whose parameters are frozen."""
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            params = list(module.parameters())
            if params and all(not p.requires_grad for p in params):
                module.eval()


def train_one_run(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    arch: str,
    use_clahe: bool,
    lr: float,
    epochs: int,
    patience: int,
    batch_size: int = 32,
    epoch_samples: int | None = None,
    seed: int = SEED,
) -> tuple[nn.Module, dict, dict]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = RupiahWatermarkDataset(train_df, use_clahe=use_clahe, is_train=True, img_size=IMG_SIZE)
    val_ds = RupiahWatermarkDataset(val_df, use_clahe=use_clahe, is_train=False, img_size=IMG_SIZE)

    num_draws = epoch_samples if epoch_samples is not None else max(len(train_ds), 192)
    sampler = make_balanced_sampler(train_ds.labels, num_samples=num_draws)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_model(arch=arch, num_classes=len(CLASS_NAMES), pretrained=True).to(device)
    class_weights = torch.tensor(ARCH_CLASS_WEIGHTS.get(arch, [1.0, 1.25]), dtype=torch.float32, device=device)
    train_criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    eval_criterion = nn.CrossEntropyLoss()

    if arch == "mobilenet_v2":
        backbone_params = [p for p in model.features.parameters() if p.requires_grad]
        head_params = [p for p in model.classifier.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": lr * 0.5},
                {"params": head_params, "lr": lr},
            ],
            weight_decay=1e-3,
        )
    else:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=1e-3,
        )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_balanced_loss": [],
        "val_acc": [],
        "val_f1_macro": [],
        "val_recall_palsu": [],
    }
    best_state = copy.deepcopy(model.state_dict())
    best_score = (-1.0, -1.0, -float("inf"))
    best_epoch = 0
    epochs_no_improve = 0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        if arch == "mobilenet_v2":
            _freeze_inactive_bn(model)

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = train_criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=2.0,
            )
            optimizer.step()

            bs = labels.size(0)
            running_loss += float(loss.item()) * bs
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += bs

        scheduler.step()
        train_loss = round(running_loss / max(total, 1), 4)
        train_acc = round(correct / max(total, 1), 4)
        val_metrics = evaluate_loader(model, val_loader, eval_criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_metrics["loss"])
        history["val_balanced_loss"].append(val_metrics["balanced_loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_f1_macro"].append(val_metrics["f1_macro"])
        history["val_recall_palsu"].append(val_metrics["recall_palsu"])

        # Rank checkpoints by Macro F1, then Palsu Recall, then lowest class-balanced validation loss
        # so both minority (Palsu) and majority (Asli) margins are optimized equally.
        candidate = (val_metrics["f1_macro"], val_metrics["recall_palsu"], -val_metrics["balanced_loss"])
        if candidate > best_score:
            best_score = candidate
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    elapsed_sec = round(time.time() - start_time, 2)
    model.load_state_dict(best_state)
    best_val_metrics = evaluate_loader(model, val_loader, eval_criterion, device)
    total_params, trainable_params = count_parameters(model)

    meta = {
        "best_epoch": best_epoch,
        "epochs_ran": len(history["train_loss"]),
        "train_time_sec": elapsed_sec,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "val_metrics": {k: v for k, v in best_val_metrics.items() if k not in ("y_true", "y_pred", "y_prob_palsu")},
    }
    return model, history, meta


def run_holdout_experiments(df_splits: pd.DataFrame) -> dict:
    train_df = df_splits[df_splits["split"] == "train"].reset_index(drop=True)
    val_df = df_splits[df_splits["split"] == "val"].reset_index(drop=True)
    test_df = df_splits[df_splits["split"] == "test"].reset_index(drop=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = nn.CrossEntropyLoss()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    holdout_results = {}

    for exp in EXPERIMENTS:
        print(f"\n[Holdout] Training {exp['name']} ({exp['arch']}, CLAHE={exp['use_clahe']})...", flush=True)
        model, history, meta = train_one_run(
            train_df=train_df,
            val_df=val_df,
            arch=exp["arch"],
            use_clahe=exp["use_clahe"],
            lr=exp["lr"],
            epochs=exp["epochs"],
            patience=exp["patience"],
            batch_size=exp["batch_size"],
            epoch_samples=exp.get("epoch_samples"),
        )

        test_ds = RupiahWatermarkDataset(test_df, use_clahe=exp["use_clahe"], is_train=False, img_size=IMG_SIZE)
        test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)
        test_metrics = evaluate_loader(model, test_loader, criterion, device)

        ckpt_path = MODELS_DIR / f"{exp['name']}.pt"
        torch.save(
            {
                "experiment_name": exp["name"],
                "arch": exp["arch"],
                "use_clahe": exp["use_clahe"],
                "img_size": IMG_SIZE,
                "class_names": CLASS_NAMES,
                "state_dict": model.state_dict(),
                "val_metrics": meta["val_metrics"],
                "test_metrics": {k: v for k, v in test_metrics.items() if k not in ("y_true", "y_pred", "y_prob_palsu")},
            },
            ckpt_path,
        )

        with (RESULTS_DIR / f"history_{exp['name']}.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        holdout_results[exp["name"]] = {
            **exp,
            **meta,
            "checkpoint": str(ckpt_path),
            "test_metrics": test_metrics,
        }
        print(
            f"  Done in {meta['train_time_sec']}s (best ep {meta['best_epoch']}/{meta['epochs_ran']}) | "
            f"Val F1={meta['val_metrics']['f1_macro']:.4f}, Val BalLoss={meta['val_metrics']['balanced_loss']:.4f} | "
            f"Test Acc={test_metrics['accuracy']:.4f}, Test F1={test_metrics['f1_macro']:.4f}, "
            f"Palsu Recall={test_metrics['recall_palsu']:.4f}",
            flush=True,
        )

    return holdout_results


def run_group_cv_experiments(df_splits: pd.DataFrame) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = nn.CrossEntropyLoss()
    cv_results = {}

    for exp in EXPERIMENTS:
        print(f"\n[4-Fold Group CV] Running {exp['name']}...", flush=True)
        oof_true = []
        oof_pred = []
        oof_prob = []
        fold_metrics = []

        for fold in range(4):
            val_df = df_splits[df_splits["cv_fold"] == fold].reset_index(drop=True)
            train_df = df_splits[df_splits["cv_fold"] != fold].reset_index(drop=True)
            model, _hist, _meta = train_one_run(
                train_df=train_df,
                val_df=val_df,
                arch=exp["arch"],
                use_clahe=exp["use_clahe"],
                lr=exp["lr"],
                epochs=10 if exp["arch"] == "mobilenet_v2" else 14,
                patience=5,
                batch_size=exp["batch_size"],
                seed=SEED + fold,
            )
            val_ds = RupiahWatermarkDataset(val_df, use_clahe=exp["use_clahe"], is_train=False, img_size=IMG_SIZE)
            val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)
            m = evaluate_loader(model, val_loader, criterion, device)
            oof_true.extend(m["y_true"])
            oof_pred.extend(m["y_pred"])
            oof_prob.extend(m["y_prob_palsu"])
            fold_metrics.append(
                {
                    "fold": fold,
                    "accuracy": m["accuracy"],
                    "f1_macro": m["f1_macro"],
                    "precision_palsu": m["precision_palsu"],
                    "recall_palsu": m["recall_palsu"],
                    "f1_palsu": m["f1_palsu"],
                    "roc_auc": m["roc_auc"],
                    "balanced_loss": m["balanced_loss"],
                }
            )
            print(
                f"  Fold {fold}: Acc={m['accuracy']:.4f}, F1_macro={m['f1_macro']:.4f}, "
                f"Palsu Recall={m['recall_palsu']:.4f}, Palsu Prec={m['precision_palsu']:.4f}, "
                f"BalLoss={m['balanced_loss']:.4f}",
                flush=True,
            )

        y_true = np.array(oof_true)
        y_pred = np.array(oof_pred)
        y_prob = np.array(oof_prob)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        pooled = {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
            "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
            "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
            "precision_palsu": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
            "recall_palsu": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
            "f1_palsu": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
            "y_true": oof_true,
            "y_pred": oof_pred,
            "y_prob_palsu": oof_prob,
        }
        cv_results[exp["name"]] = {"folds": fold_metrics, "pooled_oof": pooled}
        print(
            f"  => Pooled OOF (200 images): Acc={pooled['accuracy']:.4f}, F1_macro={pooled['f1_macro']:.4f}, "
            f"Palsu Recall={pooled['recall_palsu']:.4f}, Palsu Prec={pooled['precision_palsu']:.4f}, "
            f"AUC={pooled['roc_auc']:.4f}",
            flush=True,
        )

    return cv_results


def select_best_model(holdout_results: dict, cv_results: dict | None) -> str:
    # Rank primarily by pooled 4-fold Group CV macro F1 and Palsu recall, breaking ties with
    # holdout test macro F1, ROC-AUC, and lower balanced validation loss.
    def rank_key(name: str):
        cv_f1 = cv_results[name]["pooled_oof"]["f1_macro"] if cv_results else 0.0
        cv_rec = cv_results[name]["pooled_oof"]["recall_palsu"] if cv_results else 0.0
        cv_auc = cv_results[name]["pooled_oof"]["roc_auc"] if cv_results else 0.0
        test_f1 = holdout_results[name]["test_metrics"]["f1_macro"]
        val_bal_loss = holdout_results[name]["val_metrics"].get("balanced_loss", holdout_results[name]["val_metrics"]["loss"])
        return (cv_f1, cv_rec, test_f1, cv_auc, -val_bal_loss)

    return max(holdout_results.keys(), key=rank_key)


def main():
    parser = argparse.ArgumentParser(description="Train and compare CNN models on cleaned Money2 dataset.")
    parser.add_argument("--skip-cv", action="store_true", help="Skip 4-fold group cross-validation.")
    args = parser.parse_args()

    df_splits = pd.read_csv(SPLITS_DIR / "dataset_splits.csv")
    holdout_results = run_holdout_experiments(df_splits)
    cv_results = None if args.skip_cv else run_group_cv_experiments(df_splits)

    best_name = select_best_model(holdout_results, cv_results)
    best_src = Path(holdout_results[best_name]["checkpoint"])
    best_dst = MODELS_DIR / "best_model.pt"
    best_dst.write_bytes(best_src.read_bytes())

    summary = {
        "best_model_name": best_name,
        "best_model_path": str(best_dst),
        "holdout": holdout_results,
        "group_cv_4fold": cv_results,
    }
    with (RESULTS_DIR / "experiment_results.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nBest model selected: {best_name} -> copied to {best_dst}", flush=True)


if __name__ == "__main__":
    main()
