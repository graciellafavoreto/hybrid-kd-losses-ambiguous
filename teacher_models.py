"""
Teacher Training for Knowledge Distillation
Models: ResNet-50, DenseNet-121, ViT-Small, Swin-Base, MaxViT-Tiny
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import timm
import random
from config import BASE_PATH, TEACHER_DIR, SHARED_SPLIT_PATH, EXPERIMENT_DESC, SEED
from utils import NoduleDataset, assign_labels, evaluate, get_shared_split, load_split

# Reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# Configuration
EPOCHS = 100
LR_CNN = 5e-5
WD_CNN = 1e-3

LR_VIT = {
    "swin_transformer": 1e-5,
    "vit_small": 5e-5,
    "maxvit_tiny": 1e-5,
}
WD_VIT = 5e-5
PATIENCE = 12
BATCH = 16

TEACHERS = {
    "resnet50": "resnet50",
    "densenet121": "densenet121",
    "vit_small": "vit_small_patch16_224",
    "swin_transformer": "swin_base_patch4_window7_224",
    "maxvit_tiny": "maxvit_tiny_tf_224",
}

# Model Builder
def build_teacher(timm_name: str) -> nn.Module:
    return timm.create_model(timm_name, pretrained=True, in_chans=3, num_classes=2, drop_rate=0.3)

# Training
def train_epoch(model, loader, criterion, optimizer, device) -> float:
    model.train()
    total = 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item()

    return total / len(loader)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    print(EXPERIMENT_DESC)

    df_raw = pd.read_csv(Path(BASE_PATH) / "nodules_metadata.csv")
    get_shared_split(df_raw, SHARED_SPLIT_PATH)
    df = assign_labels(df_raw)[lambda d: d["label"] != -1].reset_index(drop=True)
    
    # Split patients into train/val/test
    df_train, df_val, df_test = load_split(df, SHARED_SPLIT_PATH)

    print(
        f"Train={len(df_train)} ({df_train['patient_id'].nunique()} pac) | "
        f"Val={len(df_val)} ({df_val['patient_id'].nunique()} pac) | "
        f"Test={len(df_test)} ({df_test['patient_id'].nunique()} pac)"
    )
    print(f"BATCH: {BATCH}\n")

    nw = min(8, os.cpu_count() or 1)

    train_loader = DataLoader(NoduleDataset(df_train, BASE_PATH, augment=True), BATCH, shuffle=True, num_workers=nw, pin_memory=True)
    train_eval_loader = DataLoader(NoduleDataset(df_train, BASE_PATH, augment=False), BATCH, shuffle=False, num_workers=nw, pin_memory=True)
    val_loader = DataLoader(NoduleDataset(df_val, BASE_PATH, augment=False), BATCH, shuffle=False, num_workers=nw, pin_memory=True)
    
    # Fixed test loader for all models and folds
    test_loader = DataLoader(NoduleDataset(df_test, BASE_PATH, augment=False), BATCH, shuffle=False, num_workers=nw, pin_memory=True)

    os.makedirs(TEACHER_DIR, exist_ok=True)
    rows = []

    n_b = (df_train["label"] == 0).sum()
    n_m = (df_train["label"] == 1).sum()
    cw = torch.tensor([len(df_train) / (2 * n_b), len(df_train) / (2 * n_m)],dtype=torch.float32,).to(device)
    criterion = nn.CrossEntropyLoss(weight=cw)

    for model_name, timm_name in TEACHERS.items():
        if model_name in ("resnet50", "densenet121"):
            LR, WEIGHT_DECAY = LR_CNN, WD_CNN
        elif model_name in ("swin_transformer", "vit_small", "maxvit_tiny"):
            LR, WEIGHT_DECAY = LR_VIT[model_name], WD_VIT
        else:
            raise ValueError(f"Error in find: {model_name}")

        print(f"Teacher: {model_name.upper()}")

        try:
            model = build_teacher(timm_name).to(device)
        except Exception as e:
            print(f"ERROR loading {model_name}: {e}\n")
            continue

        print(f"{model_name} training with LR = {LR} and weight_decay = {WEIGHT_DECAY}")
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

        ckpt_path = f"{TEACHER_DIR}/{model_name}.pth"
        best_metric = 0.0
        patience_count = 0
        history = []
        
        print(
            f"{'Ep':>3} {'Loss':>7} "
            f"{'TrAcc':>7} {'TrAUC':>7} {'TrSens':>7} "
            f"{'TrSpec':>7} {'TrMCC':>7} {'TrF1':>7} "
            f"{'ValAcc':>7} {'ValAUC':>7} {'ValSens':>7} "
            f"{'ValSpec':>7} {'ValMCC':>7} {'ValF1':>7} "
            f"{'Gap':>7}"
        )
        print("-" * 125)

        for epoch in range(EPOCHS):
            loss = train_epoch(model, train_loader, criterion, optimizer, device)

            tm_tr = evaluate(model, train_eval_loader, device)
            vm = evaluate(model, val_loader, device)
            scheduler.step()

            history.append(
                {
                    "epoch": epoch + 1,
                    "loss": loss,
                    "train_acc": tm_tr["acc"],
                    "train_auc": tm_tr["auc"],
                    "train_sens": tm_tr["sens"],
                    "train_spec": tm_tr["spec"],
                    "train_mcc": tm_tr["mcc"],
                    "val_acc": vm["acc"],
                    "val_auc": vm["auc"],
                    "val_sens": vm["sens"],
                    "val_spec": vm["spec"],
                    "val_mcc": vm["mcc"],
                    "val_f1": vm["f1"],
                }
            )

            saved = ""

            if vm["auc"] > best_metric:
                best_metric = vm["auc"]
                patience_count = 0
                torch.save(model.state_dict(), ckpt_path)
                saved = f" best {vm['auc']:.4f} *"
            else:
                patience_count += 1

            print(
                f"{epoch+1:>3} {loss:>7.4f}  "
                f"{tm_tr['acc']:>7.4f} {tm_tr['auc']:>7.4f} "
                f"{tm_tr['sens']:>7.4f} {tm_tr['spec']:>7.4f} "
                f"{tm_tr['mcc']:>7.4f}  {tm_tr['f1']:>7.4f} "
                f"{vm['acc']:>7.4f} {vm['auc']:>7.4f} "
                f"{vm['sens']:>7.4f} {vm['spec']:>7.4f} "
                f"{vm['mcc']:>7.4f} {vm['f1']:>7.4f} "
                f"{tm_tr['auc'] - vm['auc']:>7.4f}"
                f"{saved}"
            )

            if patience_count >= PATIENCE:
                print(f"Early stopping at epoch {epoch+1}")
                break

        ## Load best model for final evaluation
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
        pd.DataFrame(history).to_csv(f"{TEACHER_DIR}/{model_name}_history.csv", index=False)

        vm_f = evaluate(model, val_loader, device)
        tm_f = evaluate(model, train_eval_loader, device)
        tm = evaluate(model, test_loader, device)  # test after training on train
        tn, fp, fn, tp = tm["confusion"]

        print(f"\nBest Model Val Auc: {best_metric:.4f} | "
            f"Val MCC: {vm_f['mcc']:.4f} | Train MCC: {tm_f['mcc']:.4f}\n"
            f"Test Acc={tm['acc']:.4f} MCC={tm['mcc']:.4f} "
            f"Sens={tm['sens']:.4f} Spec={tm['spec']:.4f} F1={tm['f1']:.4f} "
            f"| TN={tn} FP={fp} FN={fn} TP={tp}\n")

        rows.append({
                "model": model_name,
                "val_auc": round(vm_f["auc"], 4),
                "val_sensitivity": round(vm_f["sens"], 4),
                "val_specificity": round(vm_f["spec"], 4),
                "val_mcc": round(vm_f["mcc"], 4),
                "val_f1": round(vm_f["f1"], 4),
                "test_accuracy": round(tm["acc"], 4),
                "test_auc": round(tm["auc"], 4),
                "test_sensitivity": round(tm["sens"], 4),
                "test_specificity": round(tm["spec"], 4),
                "test_mcc": round(tm["mcc"], 4),
                "test_f1": round(tm["f1"], 4),
            })

        del model, optimizer, scheduler
        torch.cuda.empty_cache()

    # results summary
    df_res = pd.DataFrame(rows)
    df_res.to_csv(f"{TEACHER_DIR}/teacher_results_summary.csv", index=False)

    print("\n" + "=" * 70)
    print("TEST SET EVALUATION SUMMARY")
    print("=" * 70)
    for _, row in df_res.iterrows():
        print(
            f"{row['model']:<20} "
            f"AUC {row['test_auc']:.4f} | "
            f"Sens {row['test_sensitivity']:.4f} | "
            f"Spec {row['test_specificity']:.4f} | "
            f"MCC {row['test_mcc']:.4f} | "
            f"F1 {row['test_f1']:.4f}"
        )

    print(f"\nSaved summary to: {TEACHER_DIR}/teacher_results_summary.csv")
    print(f"Checkpoints: {TEACHER_DIR}/<model>_best.pth")

if __name__ == "__main__":
    main()