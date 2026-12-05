import random
import tkinter as tk

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageTk

from data_loader import ProjectDataLoader, enhance_digit, get_transform
from evaluate import load_trained_model

CANVAS_SIZE = 280
BRUSH = 24


def build_demo():
    model, _ = load_trained_model()
    tf = get_transform()
    class_raw, class_labels, class_groups, _, class_files = ProjectDataLoader(
        return_groups=True, enhance=False
    )

    root = tk.Tk()
    root.title("CSCI 580 Group 3 - Digit Demo")
    root.configure(bg="#202020")

    # stash PhotoImages in here so python's GC doesn't eat them and turn the preview black
    state = {
        "drawing": Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0),
        "last": None,
        "pad_img": None,
        "prev_img": None,
    }
    state["pen"] = ImageDraw.Draw(state["drawing"])

    outer = tk.Frame(root, bg="#202020")
    outer.pack(padx=14, pady=12)

    left = tk.Frame(outer, bg="#202020")
    left.pack(side="left", anchor="n")

    tk.Label(left, text="Draw a digit (0 - 9)", fg="white", bg="#202020", font=("Segoe UI", 13, "bold")).pack(anchor="w", pady=(0, 5))

    pad = tk.Canvas(left, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="black", highlightthickness=1, highlightbackground="gray")
    pad.pack()

    btn_frame = tk.Frame(left, bg="#202020")
    btn_frame.pack(fill="x", pady=8)

    status_lbl = tk.Label(left, text="Freehand input", fg="lightgray", bg="#202020", font=("Segoe UI", 10))
    status_lbl.pack(anchor="w")

    right = tk.Frame(outer, bg="#202020")
    right.pack(side="left", anchor="n", padx=(22, 0))

    top_row = tk.Frame(right, bg="#202020")
    top_row.pack(fill="x")

    pbox = tk.Frame(top_row, bg="#202020")
    pbox.pack(side="left")
    tk.Label(pbox, text="28x28 Input", fg="lightgray", bg="#202020", font=("Segoe UI", 10)).pack(anchor="w")
    preview_lbl = tk.Label(pbox, bg="black", width=112, height=112)
    preview_lbl.pack(pady=4)

    rbox = tk.Frame(top_row, bg="#202020")
    rbox.pack(side="left", padx=(18, 0))
    tk.Label(rbox, text="Prediction", fg="lightgray", bg="#202020", font=("Segoe UI", 10)).pack(anchor="w")
    pred_lbl = tk.Label(rbox, text="-", fg="limegreen", bg="#202020", font=("Segoe UI", 42, "bold"))
    pred_lbl.pack(anchor="w")
    conf_lbl = tk.Label(rbox, text="", fg="lightgray", bg="#202020", font=("Segoe UI", 10))
    conf_lbl.pack(anchor="w")

    tk.Label(right, text="Softmax Probabilities", fg="white", bg="#202020", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(10, 4))
    bars = []
    for d in range(10):
        row = tk.Frame(right, bg="#202020")
        row.pack(fill="x", pady=2)
        tk.Label(row, text=f"{d}:", fg="white", bg="#202020", font=("Consolas", 10), width=3).pack(side="left")
        bar = tk.Canvas(row, width=180, height=13, bg="#383838", highlightthickness=0)
        bar.pack(side="left", padx=5)
        pct = tk.Label(row, text="0.0%", fg="lightgray", bg="#202020", font=("Consolas", 10), width=6, anchor="e")
        pct.pack(side="left")
        bars.append((bar, pct))

    @torch.no_grad()
    def run_inference(img28, true_y=None):
        zoom = Image.fromarray(img28, mode="L").resize((112, 112), Image.Resampling.NEAREST)
        state["prev_img"] = ImageTk.PhotoImage(zoom)
        preview_lbl.configure(image=state["prev_img"])

        x = tf(Image.fromarray(img28, mode="L")).unsqueeze(0)
        probs = torch.softmax(model(x), dim=1)[0].numpy()
        pred = int(probs.argmax())
        conf = float(probs[pred]) * 100.0

        if true_y is None:
            pred_lbl.configure(text=str(pred), fg="limegreen")
            conf_lbl.configure(text=f"{conf:.1f}% confidence")
        elif pred == true_y:
            pred_lbl.configure(text=str(pred), fg="limegreen")
            conf_lbl.configure(text=f"Correct (label {true_y}) | {conf:.1f}%")
        else:
            pred_lbl.configure(text=str(pred), fg="tomato")
            conf_lbl.configure(text=f"Wrong (label {true_y}) | {conf:.1f}%")

        for d, (bar, pct) in enumerate(bars):
            bar.delete("all")
            w = int(round(180 * float(probs[d])))
            if w > 0:
                bar.create_rectangle(0, 0, w, 13, fill="dodgerblue" if d == pred else "gray", width=0)
            pct.configure(text=f"{probs[d] * 100:5.1f}%")

    def clear_pad():
        state["drawing"] = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        state["pen"] = ImageDraw.Draw(state["drawing"])
        state["last"] = None
        pad.delete("all")
        status_lbl.configure(text="Freehand input")
        pred_lbl.configure(text="-", fg="limegreen")
        conf_lbl.configure(text="Draw on canvas")
        state["prev_img"] = ImageTk.PhotoImage(Image.new("L", (112, 112), 0))
        preview_lbl.configure(image=state["prev_img"])
        for bar, pct in bars:
            bar.delete("all")
            pct.configure(text="0.0%")

    # mirror strokes onto a backing PIL image because Tk Canvas PostScript export on Windows is cursed
    def paint(event):
        x = min(max(event.x, 0), CANVAS_SIZE - 1)
        y = min(max(event.y, 0), CANVAS_SIZE - 1)
        r = BRUSH // 2
        pad.create_oval(x - r, y - r, x + r, y + r, fill="white", outline="white")
        state["pen"].ellipse([x - r, y - r, x + r, y + r], fill=255)
        if state["last"] is not None:
            lx, ly = state["last"]
            pad.create_line(lx, ly, x, y, fill="white", width=BRUSH, capstyle=tk.ROUND)
            state["pen"].line([lx, ly, x, y], fill=255, width=BRUSH)
        state["last"] = (x, y)

    def finish_stroke(_event):
        state["last"] = None
        small = np.asarray(state["drawing"].resize((28, 28), Image.Resampling.BICUBIC), dtype=np.uint8)
        # ignore stray single-pixel clicks on a blank pad
        if small.max() >= 15:
            status_lbl.configure(text="Freehand input")
            run_inference(enhance_digit(small))

    def load_file_idx(idx):
        raw28 = class_raw[idx]
        true_y = int(class_labels[idx])
        state["drawing"] = Image.fromarray(raw28, mode="L").resize((CANVAS_SIZE, CANVAS_SIZE), Image.Resampling.NEAREST)
        state["pen"] = ImageDraw.Draw(state["drawing"])
        state["pad_img"] = ImageTk.PhotoImage(state["drawing"])
        pad.delete("all")
        pad.create_image(0, 0, anchor="nw", image=state["pad_img"])
        status_lbl.configure(text=f"File: {class_files[idx]} (label: {true_y})")
        run_inference(enhance_digit(raw28), true_y=true_y)

    def pick_sample(group_id=None):
        pool = np.where(class_groups == group_id)[0].tolist() if group_id else list(range(len(class_labels)))
        load_file_idx(random.choice(pool))

    pad.bind("<ButtonPress-1>", lambda e: (state.update(last=None), paint(e)))
    pad.bind("<B1-Motion>", paint)
    pad.bind("<ButtonRelease-1>", finish_stroke)

    tk.Button(btn_frame, text="Clear", command=clear_pad, padx=8).pack(side="left")
    tk.Button(btn_frame, text="Group 3 Sample", command=lambda: pick_sample(3), padx=8).pack(side="left", padx=6)
    tk.Button(btn_frame, text="Random Class Sample", command=lambda: pick_sample(None), padx=8).pack(side="left")

    clear_pad()
    return root, class_files, load_file_idx


if __name__ == "__main__":
    win, _, _ = build_demo()
    win.mainloop()
