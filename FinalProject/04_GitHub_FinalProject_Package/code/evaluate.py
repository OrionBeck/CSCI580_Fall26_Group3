import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader
from torchvision import datasets

from data_loader import ClassDigitsDataset, ProjectDataLoader, get_transform
from model import DigitMLP, model_summary

ROOT = Path(__file__).resolve().parent
BASE = ROOT if (ROOT / "results").exists() else ROOT.parent
DATA_DIR = BASE.parent / "data"
RESULTS_DIR = BASE / "results"
FIG_DIR = BASE / "figures"
FIG_DIR.mkdir(exist_ok=True)


def load_trained_model(checkpoint_path=None):
    path = RESULTS_DIR / "best_mlp.pt" if checkpoint_path is None else Path(checkpoint_path)
    # weights_only=False because we stashed the config dict in the same .pt file like animals
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["model_config"]
    model = DigitMLP(
        input_dim=cfg["input_dim"],
        hidden_sizes=cfg["hidden_sizes"],
        num_classes=cfg["num_classes"],
        activation=cfg["activation"],
        dropout=cfg["dropout"],
        use_batchnorm=cfg["use_batchnorm"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def get_predictions(model, loader):
    model.eval()
    ys, preds, probs, hidden = [], [], [], []
    for bx, by in loader:
        logits, acts = model.forward_with_activations(bx)
        p = torch.softmax(logits, dim=1)
        ys.append(by.numpy())
        preds.append(p.argmax(dim=1).numpy())
        probs.append(p.numpy())
        hidden.append(acts[-1].numpy())
    return np.concatenate(ys), np.concatenate(preds), np.concatenate(probs), np.concatenate(hidden)


def calc_stats(y_true, y_pred):
    acc = float((y_true == y_pred).mean())
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(10)), zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))
    per_digit = [
        {
            "digit": d,
            "precision": round(float(prec[d]), 4),
            "recall": round(float(rec[d]), 4),
            "f1": round(float(f1[d]), 4),
            "support": int(sup[d]),
        }
        for d in range(10)
    ]
    return {
        "count": int(len(y_true)),
        "accuracy": round(acc, 5),
        "error_rate": round(1.0 - acc, 5),
        "macro_f1": round(float(np.mean(f1)), 5),
        "per_digit": per_digit,
        "confusion_matrix": cm.tolist(),
    }


def save_architecture_plot(info, cfg):
    # drawing boxes in matplotlib is faster than fighting draw.io export margins
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    dims = info["layer_dims"]
    act = info["activation"].upper()
    bn = " + BN" if info["batchnorm"] else ""
    boxes = [
        ("Input", "28 x 28\ngrayscale", "whitesmoke"),
        ("Flatten", f"{dims[0]} inputs\n[-1, 1]", "aliceblue"),
    ]
    for i, h in enumerate(dims[1:-1], start=1):
        boxes.append((f"Hidden {i}", f"{h} units\nLinear{bn} + {act}", "honeydew"))
    boxes.append(("Output", f"{dims[-1]} classes\nLinear + Softmax", "oldlace"))

    xs = np.linspace(8.5, 91.5, len(boxes))
    bw, bh = 12.6, 18.5
    for i, (title, body, fill) in enumerate(boxes):
        cx = xs[i]
        ax.add_patch(
            FancyBboxPatch(
                (cx - bw / 2, 20 - bh / 2),
                bw,
                bh,
                boxstyle="round,pad=0.3,rounding_size=0.8",
                facecolor=fill,
                edgecolor="black",
                linewidth=1.0,
            )
        )
        ax.text(cx, 24.5, title, ha="center", va="center", fontsize=10, fontweight="bold")
        ax.text(cx, 17.5, body, ha="center", va="center", fontsize=9, linespacing=1.3)
        if i < len(boxes) - 1:
            ax.annotate(
                "",
                xy=(xs[i + 1] - bw / 2 - 0.3, 20),
                xytext=(cx + bw / 2 + 0.3, 20),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.1),
            )

    ax.set_title(
        f"MLP Architecture ({' -> '.join(map(str, dims))}) | "
        f"Params: {info['trainable_params']:,} (Linear weights: {info['linear_weights']:,}) | "
        f"{cfg.get('optimizer', 'adamw').upper()} lr={cfg.get('lr', 1e-3):g}",
        fontsize=10.5,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_mlp_architecture.png", dpi=160)
    plt.close(fig)


def save_loss_plot(history_json):
    by_id = {p["id"]: p for p in history_json["progression"]}
    runs = [
        ("iter1_baseline", "Iter 1: 1-Layer SGD", "gray"),
        ("iter3_reg_adamw", "Iter 3: 3-Layer AdamW", "tab:blue"),
        ("iter4_augmented_mlp", "Iter 4/5: Final Augmented MLP", "forestgreen"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    for key, label, color in runs:
        h = by_id[key]["history"]
        ep = np.arange(1, len(h["train_loss"]) + 1)
        axes[0].plot(ep, h["train_loss"], "--", color=color, alpha=0.75, label=f"{label} (train)")
        axes[0].plot(ep, h["val_loss"], "-", color=color, lw=1.8, label=f"{label} (val)")
        axes[1].plot(ep, np.array(h["val_acc"]) * 100, "-o", ms=3, color=color, lw=1.7, label=label)

    axes[0].set(title="Training and Validation Loss", xlabel="Epoch", ylabel="Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set(title="Validation Accuracy (n = 10,000)", xlabel="Epoch", ylabel="Accuracy (%)", ylim=(88, 100))
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_loss_curves.png", dpi=160)
    plt.close(fig)


def save_progression_plot(history_json):
    prog = history_json["progression"]
    names = ["Iter 1\n1-Layer", "Iter 2\n2-Layer", "Iter 3\n3-Layer", "Iter 4\n+Augment", "Iter 5\n+Align"]
    m_acc = [p["mnist_test_acc"] * 100 for p in prog]
    c_acc = [p["reported_class_acc"] * 100 for p in prog]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))
    x = np.arange(len(prog))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, m_acc, width=w, color="steelblue", label="MNIST Test")
    b2 = axes[0].bar(x + w / 2, c_acc, width=w, color="darkorange", label="Class Digits")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v:.1f}%", ha="center", fontsize=8)
    axes[0].set_xticks(x, names)
    axes[0].set(ylim=(0, 108), ylabel="Accuracy (%)", title="Accuracy Across Iterations")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8.5)

    sweep = history_json["tuning_sweep"]
    tags = [s["tag"].split(":")[0] for s in sweep]
    val_s = [s["best_val_acc"] * 100 for s in sweep]
    cls_s = [s["class_enhanced_acc"] * 100 for s in sweep]
    sx = np.arange(len(sweep))
    axes[1].plot(sx, val_s, "-o", color="steelblue", label="Val Acc (%)")
    axes[1].plot(sx, cls_s, "-s", color="forestgreen", label="Class Aligned (%)")
    for i, v in enumerate(cls_s):
        axes[1].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=8)
    axes[1].set_xticks(sx, tags)
    axes[1].set(ylabel="Accuracy (%)", title="Hyperparameter Sweep (H1 - H7)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_iteration_progression.png", dpi=160)
    plt.close(fig)


def save_confusion_plot(mnist_cm, class_cm, m_acc, c_acc):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))
    items = [
        (axes[0], np.array(mnist_cm), f"MNIST Test (Acc = {m_acc:.2%}, n = 10,000)", "Blues"),
        (axes[1], np.array(class_cm), f"Class Digits Aligned (Acc = {c_acc:.2%}, n = 280)", "Greens"),
    ]
    for ax, cm, title, cmap in items:
        im = ax.imshow(cm, cmap=cmap)
        ax.set(title=title, xlabel="Predicted", ylabel="True", xticks=range(10), yticks=range(10))
        cutoff = cm.max() * 0.55
        for r in range(10):
            for c in range(10):
                # skip off-diagonal zeros so the 10x10 grid isn't a wall of '0's
                if cm[r, c] > 0 or r == c:
                    ax.text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=8,
                            color="white" if cm[r, c] > cutoff else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_confusion_matrices.png", dpi=160)
    plt.close(fig)


def save_f1_plot(m_stats, c_stats):
    d = np.arange(10)
    m_f1 = [x["f1"] * 100 for x in m_stats["per_digit"]]
    c_f1 = [x["f1"] * 100 for x in c_stats["per_digit"]]
    c_pr = [x["precision"] * 100 for x in c_stats["per_digit"]]
    c_rc = [x["recall"] * 100 for x in c_stats["per_digit"]]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    axes[0].bar(d - 0.18, m_f1, width=0.36, color="steelblue", label="MNIST Test F1")
    axes[0].bar(d + 0.18, c_f1, width=0.36, color="forestgreen", label="Class F1")
    axes[0].set(xticks=d, ylim=(0, 108), xlabel="Digit", ylabel="F1 (%)", title="Per-Digit F1-Score")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(loc="lower right")

    axes[1].bar(d - 0.26, c_pr, width=0.26, color="steelblue", label="Precision")
    axes[1].bar(d, c_rc, width=0.26, color="darkorange", label="Recall")
    axes[1].bar(d + 0.26, c_f1, width=0.26, color="forestgreen", label="F1")
    axes[1].set(xticks=d, ylim=(0, 108), xlabel="Digit", ylabel="Score (%)", title="Class Set Precision / Recall / F1")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_per_digit_f1.png", dpi=160)
    plt.close(fig)


def save_group_plot(group_rows):
    x = np.arange(len(group_rows))
    raw_a = [r["raw_accuracy"] * 100 for r in group_rows]
    enh_a = [r["aligned_accuracy"] * 100 for r in group_rows]
    # paint our own group red so it's obvious on the projector
    colors = ["firebrick" if r["group_id"] == 3 else "forestgreen" for r in group_rows]

    fig, ax = plt.subplots(figsize=(11.0, 4.4))
    ax.bar(x - 0.18, raw_a, width=0.36, color="silver", label="Raw PNG")
    bars = ax.bar(x + 0.18, enh_a, width=0.36, color=colors, label="Aligned (Group 3 in red)")
    for bar, r in zip(bars, group_rows):
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", fontsize=8,
                fontweight="bold" if r["group_id"] == 3 else "normal")

    ax.set_xticks(x, [f"G{r['group_id']}\n(n={r['count']})" for r in group_rows])
    ax.set(ylim=(0, 112), ylabel="Accuracy (%)", title="Accuracy by Project Group (Groups 1 - 11)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_group_accuracy.png", dpi=160)
    plt.close(fig)


def save_alignment_examples(raw_imgs, enh_imgs, filenames, r_pred, e_pred, labels):
    idx_map = {fn: i for i, fn in enumerate(filenames)}
    # representative cursed inputs from the repo audit + one normal group 3 sample
    samples = [
        ("0-8-3.png", "G8-M3 white bg"),
        ("4-9-3.png", "G9-M3 faint ink"),
        ("3-7-3.png", "G7-M3 117x117"),
        ("7-10-1.png", "G10-M1 24x24"),
        ("5-2-2.png", "G2-M2 off-center"),
        ("8-3-3.png", "G3-M3 Group 3"),
    ]
    samples = [(fn, tag) for fn, tag in samples if fn in idx_map]
    fig, axes = plt.subplots(2, len(samples), figsize=(2.0 * len(samples), 4.3))
    for c, (fn, tag) in enumerate(samples):
        i = idx_map[fn]
        y = labels[i]
        axes[0, c].imshow(raw_imgs[i], cmap="gray", vmin=0, vmax=255)
        axes[0, c].set_title(f"{tag}\nraw pred={r_pred[i]} (y={y})", fontsize=8.5,
                             color="darkgreen" if r_pred[i] == y else "firebrick")
        axes[0, c].axis("off")

        axes[1, c].imshow(enh_imgs[i], cmap="gray", vmin=0, vmax=255)
        axes[1, c].set_title(f"aligned\npred={e_pred[i]} (y={y})", fontsize=8.5,
                             color="darkgreen" if e_pred[i] == y else "firebrick")
        axes[1, c].axis("off")

    fig.suptitle("Raw Student PNGs (Top) vs. Aligned 28x28 Inputs (Bottom)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_preprocessing_alignment.png", dpi=160)
    plt.close(fig)


def save_error_gallery(enh_imgs, labels, preds, probs, filenames):
    right = [np.where((labels == preds) & (labels == d))[0][0] for d in range(8)]
    # sort misses by confidence so the most confidently wrong ones sit on the left
    wrong = sorted(np.where(labels != preds)[0], key=lambda i: float(probs[i, preds[i]]), reverse=True)[:8]

    fig, axes = plt.subplots(2, 8, figsize=(12.6, 4.2))
    for c in range(8):
        i = right[c]
        axes[0, c].imshow(enh_imgs[i], cmap="gray", vmin=0, vmax=255)
        axes[0, c].set_title(f"{filenames[i][:-4]}\ny={labels[i]} pred={preds[i]} ({probs[i, preds[i]]*100:.0f}%)",
                             fontsize=8, color="darkgreen")
        axes[0, c].axis("off")

        axes[1, c].axis("off")
        if c < len(wrong):
            j = wrong[c]
            axes[1, c].imshow(enh_imgs[j], cmap="gray", vmin=0, vmax=255)
            axes[1, c].set_title(f"{filenames[j][:-4]}\ny={labels[j]} pred={preds[j]} ({probs[j, preds[j]]*100:.0f}%)",
                                 fontsize=8, color="firebrick")

    fig.suptitle("Sample Correct Predictions (Top) and All 7 Misclassified Class Images (Bottom)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "08_predictions_and_errors.png", dpi=160)
    plt.close(fig)


def save_weight_and_activation_plots(model, hidden_feats, labels):
    w = model.blocks[0][0].weight.detach().cpu().numpy()
    top = np.argsort(np.linalg.norm(w, axis=1))[::-1][:24]
    fig, axes = plt.subplots(3, 8, figsize=(12.0, 4.8))
    for idx, unit in enumerate(top):
        ax = axes[idx // 8, idx % 8]
        img = w[unit].reshape(28, 28)
        lim = float(np.percentile(np.abs(img), 98))
        ax.imshow(img, cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_title(f"Unit {unit}", fontsize=8)
        ax.axis("off")
    fig.suptitle("Layer 1 Weight Templates (24 Highest-Norm Units)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "09_hidden_weights.png", dpi=160)
    plt.close(fig)

    mean_act = np.stack([hidden_feats[labels == d, :48].mean(axis=0) for d in range(10)])
    rng = np.random.default_rng(42)
    # 2500 points is plenty; plotting all 10k just turns the scatter plot into soup
    idx = rng.choice(len(labels), size=min(2500, len(labels)), replace=False)
    pca = PCA(n_components=2, random_state=42)
    xy = pca.fit_transform(hidden_feats[idx])

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
    im = axes[0].imshow(mean_act, aspect="auto", cmap="viridis")
    axes[0].set(yticks=range(10), yticklabels=[f"Digit {d}" for d in range(10)],
                xlabel="Neuron index (first 48 of 128)", title="Mean Last-Layer Activations")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    cmap = plt.get_cmap("tab10")
    for d in range(10):
        m = labels[idx] == d
        axes[1].scatter(xy[m, 0], xy[m, 1], s=10, alpha=0.65, color=cmap(d), label=str(d))
    var = pca.explained_variance_ratio_.sum() * 100
    axes[1].set(xlabel="PC 1", ylabel="PC 2", title=f"2D PCA of Last Hidden Layer ({var:.1f}% var)")
    axes[1].legend(fontsize=8, ncol=2)
    axes[1].grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "10_hidden_activations.png", dpi=160)
    plt.close(fig)


def main():
    model, _ = load_trained_model()
    info = model_summary(model)
    history_json = json.loads((RESULTS_DIR / "training_history.json").read_text(encoding="utf-8"))

    mnist_test = datasets.MNIST(str(DATA_DIR), download=True, train=False, transform=get_transform())
    mnist_loader = DataLoader(mnist_test, batch_size=512, shuffle=False)

    raw_imgs, labels, groups, members, filenames = ProjectDataLoader(return_groups=True, enhance=False)
    enh_imgs, _ = ProjectDataLoader(enhance=True)
    raw_loader = DataLoader(ClassDigitsDataset(raw_imgs, labels), batch_size=256, shuffle=False)
    enh_loader = DataLoader(ClassDigitsDataset(enh_imgs, labels), batch_size=256, shuffle=False)

    m_true, m_pred, _, m_hid = get_predictions(model, mnist_loader)
    r_true, r_pred, _, _ = get_predictions(model, raw_loader)
    e_true, e_pred, e_probs, _ = get_predictions(model, enh_loader)

    m_stats = calc_stats(m_true, m_pred)
    r_stats = calc_stats(r_true, r_pred)
    e_stats = calc_stats(e_true, e_pred)

    # some groups are still missing a member PR upstream so count varies (10, 20, or 30)
    group_rows = []
    for gid in sorted(np.unique(groups)):
        mask = groups == gid
        r_acc = float((r_pred[mask] == labels[mask]).mean())
        e_acc = float((e_pred[mask] == labels[mask]).mean())
        _, _, gf1, _ = precision_recall_fscore_support(
            labels[mask], e_pred[mask], labels=list(range(10)), zero_division=0
        )
        group_rows.append({
            "group_id": int(gid),
            "count": int(mask.sum()),
            "members_present": sorted(int(m) for m in np.unique(members[mask])),
            "raw_accuracy": round(r_acc, 5),
            "raw_error_rate": round(1.0 - r_acc, 5),
            "aligned_accuracy": round(e_acc, 5),
            "aligned_error_rate": round(1.0 - e_acc, 5),
            "aligned_macro_f1": round(float(np.mean(gf1)), 5),
            "correct_aligned": int((e_pred[mask] == labels[mask]).sum()),
        })

    errors = [
        {
            "file": filenames[i],
            "group_id": int(groups[i]),
            "member_id": int(members[i]),
            "true_digit": int(labels[i]),
            "predicted_digit": int(e_pred[i]),
            "confidence": round(float(e_probs[i, e_pred[i]]), 4),
        }
        for i in np.where(e_pred != labels)[0]
    ]

    out = {
        "model_summary": info,
        "mnist_test": m_stats,
        "class_raw": r_stats,
        "class_aligned": e_stats,
        "per_group": group_rows,
        "misclassified_aligned": errors,
    }
    (RESULTS_DIR / "evaluation_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    with (RESULTS_DIR / "per_group_summary.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["group_id", "count", "raw_accuracy", "raw_error_rate", "aligned_accuracy", "aligned_error_rate", "aligned_macro_f1", "correct_aligned"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in group_rows:
            writer.writerow({k: r[k] for k in fields})

    with (RESULTS_DIR / "per_digit_f1.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["digit", "mnist_precision", "mnist_recall", "mnist_f1", "class_precision", "class_recall", "class_f1", "class_support"])
        for d in range(10):
            md, cd = m_stats["per_digit"][d], e_stats["per_digit"][d]
            writer.writerow([d, md["precision"], md["recall"], md["f1"], cd["precision"], cd["recall"], cd["f1"], cd["support"]])

    save_architecture_plot(info, history_json["final_model_config"])
    save_loss_plot(history_json)
    save_progression_plot(history_json)
    save_confusion_plot(m_stats["confusion_matrix"], e_stats["confusion_matrix"], m_stats["accuracy"], e_stats["accuracy"])
    save_f1_plot(m_stats, e_stats)
    save_group_plot(group_rows)
    save_alignment_examples(raw_imgs, enh_imgs, filenames, r_pred, e_pred, labels)
    save_error_gallery(enh_imgs, labels, e_pred, e_probs, filenames)
    save_weight_and_activation_plots(model, m_hid, m_true)

    print(f"MNIST Test (n={m_stats['count']}):  acc={m_stats['accuracy']:.2%}, err={m_stats['error_rate']:.2%}, macro_f1={m_stats['macro_f1']:.4f}")
    print(f"Class Raw  (n={r_stats['count']}):    acc={r_stats['accuracy']:.2%}, err={r_stats['error_rate']:.2%}, macro_f1={r_stats['macro_f1']:.4f}")
    print(f"Class Aligned (n={e_stats['count']}): acc={e_stats['accuracy']:.2%}, err={e_stats['error_rate']:.2%}, macro_f1={e_stats['macro_f1']:.4f}")
    print("\nPer-group accuracy (raw -> aligned):")
    for r in group_rows:
        print(f"  Group {r['group_id']:2d} (n={r['count']:2d}): {r['raw_accuracy']:6.2%} -> {r['aligned_accuracy']:6.2%} ({r['correct_aligned']}/{r['count']})")
    print(f"\nWrote figures to {FIG_DIR} and CSV/JSON metrics to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
