import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets

from data_loader import ClassDigitsDataset, ProjectDataLoader, get_transform
from model import DigitMLP, model_summary

ROOT = Path(__file__).resolve().parent
BASE = ROOT if (ROOT / "results").exists() else ROOT.parent
DATA_DIR = BASE.parent / "data"
RESULTS_DIR = BASE / "results"
RESULTS_DIR.mkdir(exist_ok=True)

SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_mnist_splits(val_size=10000, seed=SEED):
    tf = get_transform()
    train_raw = datasets.MNIST(str(DATA_DIR), download=True, train=True, transform=tf)
    test_raw = datasets.MNIST(str(DATA_DIR), download=True, train=False, transform=tf)

    # pull all 60k images into one tensor up front because re-running PIL transforms
    # across 11 models x 22 epochs on CPU was painfully slow
    tr_loader = DataLoader(train_raw, batch_size=2000, shuffle=False)
    te_loader = DataLoader(test_raw, batch_size=2000, shuffle=False)

    train_x = torch.cat([bx for bx, _ in tr_loader], dim=0)
    train_y = torch.cat([by for _, by in tr_loader], dim=0)
    test_x = torch.cat([bx for bx, _ in te_loader], dim=0)
    test_y = torch.cat([by for _, by in te_loader], dim=0)

    full = TensorDataset(train_x, train_y)
    gen = torch.Generator().manual_seed(seed)
    tr_sub, va_sub = random_split(full, [len(full) - val_size, val_size], generator=gen)

    return (
        TensorDataset(train_x[tr_sub.indices], train_y[tr_sub.indices]),
        TensorDataset(train_x[va_sub.indices], train_y[va_sub.indices]),
        TensorDataset(test_x, test_y),
    )


def augment_batch(x):
    # map [-1, 1] back to [0, 1] first so zero-padding is actually black and not middle gray
    # (learned that one the hard way)
    img = (x + 1.0) * 0.5
    b = img.size(0)

    ang = (torch.rand(b) * 24.0 - 12.0) * (math.pi / 180.0)
    sc = torch.rand(b) * 0.22 + 0.89
    sh = (torch.rand(b) * 12.0 - 6.0) * (math.pi / 180.0)
    tx = torch.rand(b) * 0.16 - 0.08
    ty = torch.rand(b) * 0.16 - 0.08

    c = torch.cos(ang) / sc
    s = torch.sin(ang) / sc

    theta = torch.zeros(b, 2, 3, dtype=img.dtype)
    theta[:, 0, 0] = c
    theta[:, 0, 1] = -s + sh * c
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = s
    theta[:, 1, 1] = c + sh * s
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, img.size(), align_corners=False)
    warped = F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    # DIY 3x3 thicken/thin pass on random samples so MS Paint fat brushes and 1px pencils both survive
    r = torch.rand(b, 1, 1, 1)
    nb = F.pad(warped, (1, 1, 1, 1), mode="replicate").unfold(2, 3, 1).unfold(3, 3, 1)
    warped = torch.where(r < 0.20, 0.55 * warped + 0.45 * nb.amax(dim=(-2, -1)), warped)
    warped = torch.where(r > 0.85, 0.65 * warped + 0.35 * nb.amin(dim=(-2, -1)), warped)

    return torch.clamp(warped * 2.0 - 1.0, -1.0, 1.0)


@torch.no_grad()
def evaluate_loader(model, loader, loss_fn):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    for bx, by in loader:
        logits = model(bx)
        loss_sum += float(loss_fn(logits, by).item()) * by.size(0)
        correct += int((logits.argmax(dim=1) == by).sum().item())
        total += by.size(0)
    return loss_sum / total, correct / total


def train_model(cfg, train_ds, val_ds, seed=SEED):
    set_seed(seed)
    model = DigitMLP(
        hidden_sizes=cfg["hidden_sizes"],
        activation=cfg.get("activation", "relu"),
        dropout=cfg.get("dropout", 0.0),
        use_batchnorm=cfg.get("batchnorm", False),
    )

    epochs = cfg.get("epochs", 15)
    lr = cfg.get("lr", 1e-3)
    wd = cfg.get("weight_decay", 0.0)

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=cfg.get("batch_size", 128), shuffle=True, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    loss_fn = nn.CrossEntropyLoss()
    if cfg.get("optimizer", "adamw") == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=cfg.get("momentum", 0.0), weight_decay=wd)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    sched = None
    if cfg.get("cosine_lr", False):
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc, best_val_loss, best_epoch = -1.0, float("inf"), 1
    best_state = copy.deepcopy(model.state_dict())

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum, correct, seen = 0.0, 0, 0

        for bx, by in train_loader:
            if cfg.get("augment", False):
                bx = augment_batch(bx)
            logits = model(bx)
            loss = loss_fn(logits, by)

            opt.zero_grad()
            loss.backward()
            opt.step()

            loss_sum += float(loss.item()) * by.size(0)
            correct += int((logits.argmax(dim=1) == by).sum().item())
            seen += by.size(0)

        if sched is not None:
            sched.step()

        va_loss, va_acc = evaluate_loader(model, val_loader, loss_fn)
        history["train_loss"].append(round(loss_sum / seen, 5))
        history["train_acc"].append(round(correct / seen, 5))
        history["val_loss"].append(round(va_loss, 5))
        history["val_acc"].append(round(va_acc, 5))

        # break ties on val loss so we don't randomly overwrite a cleaner epoch
        if va_acc > best_val_acc or (va_acc == best_val_acc and va_loss < best_val_loss):
            best_val_acc, best_val_loss, best_epoch = va_acc, va_loss, ep
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    stats = {
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 5),
        "best_val_loss": round(best_val_loss, 5),
        "seconds": round(time.time() - t0, 2),
    }
    return model, history, stats


def main():
    print("Loading MNIST (50k train / 10k val / 10k test)...")
    train_ds, val_ds, test_ds = load_mnist_splits(val_size=10000, seed=SEED)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)

    raw_imgs, raw_lbls = ProjectDataLoader(enhance=False)
    enh_imgs, enh_lbls = ProjectDataLoader(enhance=True)
    raw_loader = DataLoader(ClassDigitsDataset(raw_imgs, raw_lbls), batch_size=256, shuffle=False)
    enh_loader = DataLoader(ClassDigitsDataset(enh_imgs, enh_lbls), batch_size=256, shuffle=False)

    loss_fn = nn.CrossEntropyLoss()

    # step-by-step progression for the slides/report so we can show what actually moved the needle
    stages = [
        {"id": "iter1_baseline", "name": "Iter 1: 1-Layer MLP (SGD)", "hidden_sizes": [128], "activation": "relu", "dropout": 0.0, "batchnorm": False, "optimizer": "sgd", "lr": 0.01, "momentum": 0.0, "weight_decay": 0.0, "batch_size": 64, "epochs": 15, "cosine_lr": False, "augment": False},
        {"id": "iter2_two_layer_mom", "name": "Iter 2: 2-Layer MLP (SGD + Momentum)", "hidden_sizes": [256, 128], "activation": "relu", "dropout": 0.0, "batchnorm": False, "optimizer": "sgd", "lr": 0.02, "momentum": 0.9, "weight_decay": 1e-4, "batch_size": 64, "epochs": 15, "cosine_lr": False, "augment": False},
        {"id": "iter3_reg_adamw", "name": "Iter 3: 3-Layer MLP + BN + Dropout (AdamW)", "hidden_sizes": [512, 256, 128], "activation": "gelu", "dropout": 0.2, "batchnorm": True, "optimizer": "adamw", "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 128, "epochs": 20, "cosine_lr": True, "augment": False},
        {"id": "iter4_augmented_mlp", "name": "Iter 4: 3-Layer MLP + Augmentation", "hidden_sizes": [512, 256, 128], "activation": "gelu", "dropout": 0.2, "batchnorm": True, "optimizer": "adamw", "lr": 1.2e-3, "weight_decay": 1e-4, "batch_size": 128, "epochs": 25, "cosine_lr": True, "augment": True},
    ]

    progression = []
    models = {}
    print("\nTraining progression stages:")
    for cfg in stages:
        model, hist, stats = train_model(cfg, train_ds, val_ds, seed=SEED)
        models[cfg["id"]] = model
        m_loss, m_acc = evaluate_loader(model, test_loader, loss_fn)
        r_loss, r_acc = evaluate_loader(model, raw_loader, loss_fn)
        e_loss, e_acc = evaluate_loader(model, enh_loader, loss_fn)

        progression.append({
            "id": cfg["id"],
            "name": cfg["name"],
            "config": cfg,
            "summary": model_summary(model),
            "stats": stats,
            "mnist_test_acc": round(m_acc, 5),
            "mnist_test_loss": round(m_loss, 5),
            "class_raw_acc": round(r_acc, 5),
            "class_raw_loss": round(r_loss, 5),
            "class_enhanced_acc": round(e_acc, 5),
            "class_enhanced_loss": round(e_loss, 5),
            "evaluated_class_mode": "raw",
            "reported_class_acc": round(r_acc, 5),
            "history": hist,
        })
        print(f"  {cfg['name']} -> val={stats['best_val_acc']:.2%}, mnist={m_acc:.2%}, class_raw={r_acc:.2%}, class_aligned={e_acc:.2%} ({stats['seconds']}s)")

    # Iter 5 is the same trained weights evaluated with enhance_digit() turned on
    last = progression[-1]
    progression.append({
        **last,
        "id": "iter5_final_aligned",
        "name": "Iter 5: Augmented MLP + Class Alignment",
        "config": {**last["config"], "class_image_alignment": True},
        "evaluated_class_mode": "enhanced",
        "reported_class_acc": last["class_enhanced_acc"],
    })

    # H4 ends up winning on val even with dropout=0 because augment_batch already bullies the weights plenty
    sweep_configs = [
        ("H1: [256, 128], ReLU, lr=1e-3, drop=0.2", [256, 128], "relu", 1e-3, 0.2),
        ("H2: [512, 256, 128], ReLU, lr=1e-3, drop=0.2", [512, 256, 128], "relu", 1e-3, 0.2),
        ("H3: [512, 256, 128], GELU, lr=3e-4, drop=0.2", [512, 256, 128], "gelu", 3e-4, 0.2),
        ("H4: [512, 256, 128], GELU, lr=1.2e-3, drop=0.0", [512, 256, 128], "gelu", 1.2e-3, 0.0),
        ("H5: [512, 256, 128], GELU, lr=1.2e-3, drop=0.2", [512, 256, 128], "gelu", 1.2e-3, 0.2),
        ("H6: [512, 256, 128], GELU, lr=3e-3, drop=0.35", [512, 256, 128], "gelu", 3e-3, 0.35),
        ("H7: [768, 384, 192], GELU, lr=1e-3, drop=0.25", [768, 384, 192], "gelu", 1e-3, 0.25),
    ]

    print("\nHyperparameter tuning sweep:")
    sweep_rows = []
    best_model = models["iter4_augmented_mlp"]
    best_cfg = stages[-1]
    best_val = progression[-2]["stats"]["best_val_acc"]
    best_hist = progression[-2]["history"]
    best_stats = progression[-2]["stats"]

    for tag, hs, act, lr, drop in sweep_configs:
        cfg = {
            "hidden_sizes": hs,
            "activation": act,
            "dropout": drop,
            "batchnorm": True,
            "optimizer": "adamw",
            "lr": lr,
            "weight_decay": 1e-4,
            "batch_size": 128,
            "epochs": 22,
            "cosine_lr": True,
            "augment": True,
        }
        model, hist, stats = train_model(cfg, train_ds, val_ds, seed=SEED)
        _, m_acc = evaluate_loader(model, test_loader, loss_fn)
        _, r_acc = evaluate_loader(model, raw_loader, loss_fn)
        _, e_acc = evaluate_loader(model, enh_loader, loss_fn)
        info = model_summary(model)

        sweep_rows.append({
            "tag": tag,
            "hidden_sizes": hs,
            "activation": act,
            "lr": lr,
            "dropout": drop,
            "trainable_params": info["trainable_params"],
            "best_val_acc": stats["best_val_acc"],
            "best_val_loss": stats["best_val_loss"],
            "mnist_test_acc": round(m_acc, 5),
            "class_raw_acc": round(r_acc, 5),
            "class_enhanced_acc": round(e_acc, 5),
        })
        print(f"  {tag} -> val={stats['best_val_acc']:.2%}, mnist={m_acc:.2%}, class_aligned={e_acc:.2%}")

        if stats["best_val_acc"] > best_val:
            best_val, best_model, best_cfg, best_hist, best_stats = (
                stats["best_val_acc"],
                model,
                cfg,
                hist,
                stats,
            )

    fm_loss, fm_acc = evaluate_loader(best_model, test_loader, loss_fn)
    fr_loss, fr_acc = evaluate_loader(best_model, raw_loader, loss_fn)
    fe_loss, fe_acc = evaluate_loader(best_model, enh_loader, loss_fn)
    final_info = model_summary(best_model)

    progression[-1].update({
        "config": {**best_cfg, "class_image_alignment": True},
        "summary": final_info,
        "stats": best_stats,
        "mnist_test_acc": round(fm_acc, 5),
        "mnist_test_loss": round(fm_loss, 5),
        "class_raw_acc": round(fr_acc, 5),
        "class_raw_loss": round(fr_loss, 5),
        "class_enhanced_acc": round(fe_acc, 5),
        "class_enhanced_loss": round(fe_loss, 5),
        "reported_class_acc": round(fe_acc, 5),
        "history": best_hist,
    })

    ckpt_path = RESULTS_DIR / "best_mlp.pt"
    torch.save(
        {
            "model_state_dict": best_model.state_dict(),
            "model_config": {
                "input_dim": 784,
                "hidden_sizes": list(best_model.hidden_sizes),
                "num_classes": 10,
                "activation": best_model.activation_name,
                "dropout": best_model.dropout_rate,
                "use_batchnorm": best_model.use_batchnorm,
            },
            "summary": final_info,
            "val_acc": best_stats["best_val_acc"],
            "mnist_test_acc": round(fm_acc, 5),
            "class_enhanced_acc": round(fe_acc, 5),
        },
        ckpt_path,
    )

    out = {
        "seed": SEED,
        "split_sizes": {"train": 50000, "val": 10000, "mnist_test": 10000, "class_digits": len(raw_imgs)},
        "final_model_summary": final_info,
        "final_model_config": best_cfg,
        "progression": progression,
        "tuning_sweep": sweep_rows,
    }
    (RESULTS_DIR / "training_history.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\nSaved checkpoint: {ckpt_path}")
    print(f"MNIST test accuracy:    {fm_acc:.2%}")
    print(f"Class digits (raw):     {fr_acc:.2%}")
    print(f"Class digits (aligned): {fe_acc:.2%}")


if __name__ == "__main__":
    main()
