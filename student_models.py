"""
Knowledge Distillation - Student: MobileNetV2
4 distillation functions x 3 temperatures x 3 best teachers x 3 alphas x 1 student = 108 experiments
Distillation loss variants: D_L (classic), D_L1 (KL+MSE), D_L2 (KL+Focal), D_L3 (KL+MSE+Focal)
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from pathlib import Path
import timm
import random
from config import *
from utils import NoduleDataset, assign_labels, evaluate, load_split
from sklearn.metrics import matthews_corrcoef, roc_auc_score, confusion_matrix

# Reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

TEACHER_RUN = ["vit_small", "swin_transformer", "densenet121"] #best teacher models selected based on validation AUC of previous training 
def get_teacher_ckpt(name: str):
    """Finds the teacher model based on saved checkpoints"""
    ckpt_path = Path(TEACHER_DIR) / f"{name}.pth"
    if not ckpt_path.exists():
        return None
    return ckpt_path

# function to build teacher and student models
def build_teacher(name: str, ckpt, device) -> nn.Module:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    model = timm.create_model(TEACHERS[name], pretrained=False, in_chans=3, num_classes=2)
    print(f"Teacher {name}: {Path(ckpt).name}")
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model

def build_student(name: str, device) -> nn.Module:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    return timm.create_model(
        STUDENTS[name], pretrained=True, in_chans=3, num_classes=2, drop_rate=0.3
    ).to(device)


# Distillation loss
def focal_loss_soft(p_s: torch.Tensor, p_t: torch.Tensor, gamma) -> torch.Tensor:
    """Focal loss between soft probability distributions"""
    return (-((1 - p_s) ** gamma) * p_t * torch.log(p_s + 1e-8)).sum(dim=1).mean()

def distillation_loss(
    s_logits,
    t_logits,
    y_hard,
    cw,
    loss_variant: str,
    T: int,
    alpha: float,
    gamma: float,
) -> torch.Tensor:

    CE = nn.CrossEntropyLoss(weight=cw)(s_logits, y_hard)

    # Temperature scaling
    s_soft = F.softmax(s_logits / T, dim=1)
    t_soft = F.softmax(t_logits / T, dim=1)

    kl = F.kl_div(F.log_softmax(s_logits / T, dim=1), t_soft, reduction="batchmean")

    if loss_variant == "classic":
        D = kl
    elif loss_variant == "kl_mse":
        D = kl + F.mse_loss(s_soft, t_soft)
    elif loss_variant == "kl_focal":
        D = kl + focal_loss_soft(s_soft, t_soft, gamma)
    elif loss_variant == "kl_mse_focal":
        D = kl + F.mse_loss(s_soft, t_soft) + focal_loss_soft(s_soft, t_soft, gamma)
    else:
        raise ValueError(f"Unknown loss variant: {loss_variant}")

    return (1 - alpha) * CE + alpha * (T**2) * D

# Training
def train_epoch(student, teacher, loader, optimizer, cw, loss_variant, T, alpha, gamma, device) -> float:
    student.train()
    total = 0.0
    all_y, all_prob = [], []

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        s_logits = student(x)

        with torch.no_grad():
            t_logits = teacher(x)

        loss = distillation_loss(s_logits, t_logits, y, cw, loss_variant, T, alpha, gamma)
        loss.backward()
        optimizer.step()

        total += loss.item()
        all_prob.append(torch.softmax(s_logits.detach(), dim=1)[:, 1].cpu())
        all_y.append(y.cpu())

    y_true = torch.cat(all_y).numpy()
    prob = torch.cat(all_prob).numpy()
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()

    return {
        "loss": round(total / len(loader), 4),
        "acc": round((tn + tp) / len(y_true), 4),
        "auc": round(roc_auc_score(y_true, prob), 4),
        "sens": round(tp / (tp + fn + 1e-8), 4),
        "spec": round(tn / (tn + fp + 1e-8), 4),
        "f1": round(2 * tp / (2 * tp + fp + fn + 1e-8), 4),
        "mcc": round(matthews_corrcoef(y_true, pred), 4),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_exp = len(TEACHER_RUN) * len(STUDENTS) * len(TEMPERATURES) * len(LOSS_VARIANTS) * len(ALPHA) 

    print(f"Device: {device}")
    print(f"Temperatures: {TEMPERATURES} | Alpha: {ALPHA} | Focal gamma: {FOCAL_GAMMA}")
    print(f"Total experiments: {total_exp}\n")
    print(f"Fixed hyperparameters: LR={LR} | Epochs={EPOCHS} | Batch={BATCH} | Patience={PATIENCE}\n")

    # Data from same split
    print(EXPERIMENT_DESC)
    df = pd.read_csv(Path(BASE_PATH) / "nodules_metadata.csv")
    df = assign_labels(df)[lambda d: d["label"] != -1].reset_index(drop=True)

    # load exact split
    df_train, df_val, df_test = load_split(df, path=SHARED_SPLIT_PATH)
    assert len(df_train) + len(df_val) + len(df_test) == len(df), "split não bate com o df atual"

    print(f"Train={len(df_train)} | Val={len(df_val)} | Test={len(df_test)}\n")

    nw = min(4, os.cpu_count() or 1)

    def make_loader(d, augment, shuffle):
        return DataLoader(
            NoduleDataset(d, BASE_PATH, augment=augment),
            BATCH,
            shuffle=shuffle,
            num_workers=nw,
            pin_memory=True,
        )

    test_loader = make_loader(df_test, False, False)  # fixed test

    os.makedirs(CKPT_DIR, exist_ok=True)

    # resume
    csv_path = f"{CKPT_DIR}/all_val_results.csv"
    done_keys = set()

    if os.path.exists(csv_path):
        all_results = pd.read_csv(csv_path).to_dict("records")
        all_results = [r for r in all_results if os.path.exists(r["ckpt_path"])]

        for row in all_results:
            done_keys.add(
                (
                    row["teacher"],
                    row["student"],
                    int(row["tau"]),
                    row["loss_variant"],
                    float(row["alpha"]),
                )
            )

        print(f"[RESUME] {len(done_keys)} experiments already completed")
    else:
        all_results = []

    exp_count = 0

    # phase1 - destillation ckpt saved based on best validation AUC
    for teacher_name in TEACHER_RUN:
        t_ckpt = get_teacher_ckpt(teacher_name)
        if t_ckpt is None:
            print(f"[SKIP] {teacher_name}: none {teacher_name} in {TEACHER_DIR}")
            continue

        n_b = (df_train["label"] == 0).sum()
        n_m = (df_train["label"] == 1).sum()
        cw = torch.tensor(
            [len(df_train) / (2 * n_b), len(df_train) / (2 * n_m)], dtype=torch.float32
        ).to(device)
        train_loader = make_loader(df_train, True, True)
        val_loader = make_loader(df_val, False, False)
        teacher = build_teacher(teacher_name, t_ckpt, device)

        for student_name in STUDENTS:
            for T in TEMPERATURES:
                print("=" * 85)
                print(f"Teacher={teacher_name.upper()} | Student={student_name} | T={T}")
                print("=" * 85)

                for loss_variant in LOSS_VARIANTS:
                    vlabel = VARIANT_LABEL[loss_variant]
                    gamma = FOCAL_GAMMA if "focal" in loss_variant else None

                    for alpha in ALPHA:
                        g_tag = f"_g{gamma}" if gamma is not None else ""
                        ckpt_path = (
                            f"{CKPT_DIR}/{teacher_name}_{student_name}_T{T}_"
                            f"{loss_variant}_a{alpha}{g_tag}.pth"
                        )

                        exp_count += 1
                        skip_key = (teacher_name,student_name,int(T),loss_variant,float(alpha))
                        if skip_key in done_keys:
                            print(f"[{exp_count}/{total_exp}] {vlabel} a={alpha} g={gamma} -> ALREADY COMPLETED, skipping.")
                            continue

                        print(f"\n[{exp_count}/{total_exp}] Loss: {vlabel} | alpha={alpha} | gamma={gamma}")
                        print(f"{'':>3} {'--- TRAIN ---':^50}  {'--- VAL ---':^47}")
                        print(
                            f"{'Ep':>3} {'Loss':>8} {'Acc':>7} {'AUC':>7} {'Sens':>7} {'Spec':>7} {'F1':>7} {'MCC':>7}  "
                            f"{'Acc':>7} {'AUC':>7} {'Sens':>7} {'Spec':>7} {'F1':>7} {'MCC':>7}"
                        )
                        print("-" * 112)

                        student = build_student(student_name, device)
                        optimizer = torch.optim.AdamW(student.parameters(), lr=LR, weight_decay=0.05)
                        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
                        best_metric, train_best, patience_count = -1.0, None, 0

                        for epoch in range(EPOCHS):
                            train = train_epoch(student, teacher, train_loader, optimizer, cw, loss_variant, T, alpha, gamma, device,)
                            vm = evaluate(student, val_loader, device)
                            scheduler.step()

                            saved = ""
                            bAUC = vm["auc"]
                            if bAUC > best_metric:
                                best_metric, train_best, patience_count = (
                                    bAUC,
                                    train,
                                    0,
                                )
                                torch.save(student.state_dict(), ckpt_path)
                                saved = f" best {bAUC:.4f} *"
                            else:
                                patience_count += 1

                            print(
                                f"{epoch+1:>3} {train['loss']:>8.4f} "
                                f"{train['acc']:>7.4f} {train['auc']:>7.4f} {train['sens']:>7.4f} {train['spec']:>7.4f} {train['f1']:>7.4f} {train['mcc']:>7.4f}  "
                                f"{vm['acc']:>7.4f} {vm['auc']:>7.4f} {vm['sens']:>7.4f} {vm['spec']:>7.4f} {vm['f1']:>7.4f} {vm['mcc']:>7.4f}{saved}"
                            )

                            if patience_count >= PATIENCE:
                                print(f"Early stopping at the epoch {epoch+1}")
                                break

                        # final evaluation of saved ckpt
                        student.load_state_dict(
                            torch.load(
                                ckpt_path, map_location=device, weights_only=False
                            )
                        )
                        vm_f = evaluate(student, val_loader, device)
                        print(f"\n  BEST Val AUC: {best_metric:.4f} | Val AUC: {vm_f['auc']:.4f}\n")

                        all_results.append(
                            {
                                "teacher": teacher_name,
                                "student": student_name,
                                "tau": T,
                                "loss": vlabel,
                                "loss_variant": loss_variant,
                                "alpha": alpha,
                                "gamma": gamma,
                                "ckpt_path": ckpt_path,
                                "train_acc": round(train_best["acc"], 4),
                                "train_auc": round(train_best["auc"], 4),
                                "train_sens": round(train_best["sens"], 4),
                                "train_spec": round(train_best["spec"], 4),
                                "train_f1": round(train_best["f1"], 4),
                                "val_acc": round(vm_f["acc"], 4),
                                "val_auc": round(vm_f["auc"], 4),
                                "val_sens": round(vm_f["sens"], 4),
                                "val_spec": round(vm_f["spec"], 4),
                                "val_f1": round(vm_f["f1"], 4),
                                "val_mcc": round(vm_f["mcc"], 4),
                                "experiment": EXPERIMENT,
                            }
                        )
                        pd.DataFrame(all_results).to_csv(csv_path, index=False)
                        del student, optimizer, scheduler
                        torch.cuda.empty_cache()

        del teacher
        torch.cuda.empty_cache()

    print(f"\nSaved:\n{csv_path}")

    df_res = pd.DataFrame(all_results)
    if df_res.empty:
        print("\n[ERROR] No experiments were executed. Check teacher checkpoints")
        return

    print("\n" + "=" * 112)
    print("FINAL SELECTION = Based on Validation AUC")
    print("=" * 112)

    final_results = []
    for s_name in STUDENTS:
        sub = df_res[df_res["student"] == s_name]
        if sub.empty:
            continue

        best_row = sub.loc[sub["val_auc"].idxmax()]
        print(f"\n[{s_name}] Best configuration (val_auc={best_row['val_auc']:.4f}):")
        print(
            f"Teacher={best_row['teacher']} | "
            f"Loss={best_row['loss']} | tau={int(best_row['tau'])} | "
            f"alpha={best_row['alpha']}"
        )

        student = timm.create_model(STUDENTS[s_name], pretrained=False, in_chans=3, num_classes=2, drop_rate=0.3).to(device)
        student.load_state_dict(torch.load(best_row["ckpt_path"], map_location=device, weights_only=False))

        tm = evaluate(student, test_loader, device)
        tn, fp, fn, tp = tm["confusion"]
        print(
            f"  Test -> Acc={tm['acc']:.4f} AUC={tm['auc']:.4f} "
            f"Sensitivity={tm['sens']:.4f} Specificity={tm['spec']:.4f}"
        )
        print(f"  Confusion: TN={tn} FP={fp} FN={fn} TP={tp}")

        final_results.append(
            {
                "student": s_name,
                "teacher": best_row["teacher"],
                "tau": int(best_row["tau"]),
                "loss": best_row["loss"],
                "alpha": best_row["alpha"],
                "gamma": best_row["gamma"],
                "val_mcc": round(best_row["val_mcc"], 4),
                "val_auc": best_row["val_auc"],
                "test_acc": round(tm["acc"], 4),
                "test_auc": round(tm["auc"], 4),
                "test_sens": round(tm["sens"], 4),
                "test_spec": round(tm["spec"], 4),
                "test_f1": round(tm["f1"], 4),
                "experiment": EXPERIMENT,
                "test_mcc": round(tm["mcc"], 4),
            }
        )

    pd.DataFrame(final_results).to_csv(
        f"{CKPT_DIR}/final_test_results.csv", index=False
    )


if __name__ == "__main__":
    main()