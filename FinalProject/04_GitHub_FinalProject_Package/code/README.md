# CSCI 580 Final Project - Group 3

Handwritten digit recognition with a feedforward MLP in PyTorch, trained on MNIST and tested on the Fall 2026 class handwritten digit set.

**Group 3:** Erik Siemsen (Member 1), Logan Roche (Member 2), Orion Beck (Member 3)

## Setup

```bash
pip install torch torchvision numpy matplotlib pillow scikit-learn
```

## Files

- `data_loader.py` - `ProjectDataLoader()`, Task 3 transforms (`ToTensor` + `Normalize(0.5, 0.5)`), MNIST splits, and `enhance_digit()`.
- `model.py` - `DigitMLP` (`Flatten`, `Linear`, `BatchNorm1d`, `ReLU`/`GELU`, `Dropout`).
- `train.py` - Runs the 5 training iterations + hyperparameter sweep and saves `results/best_mlp.pt`.
- `evaluate.py` - Evaluates `best_mlp.pt` on MNIST test and class digits (per digit and Groups 1-11), writes CSV/JSON tables to `results/`, and saves plots to `figures/`.
- `demo.py` - Tkinter drawing pad and class image viewer for live predictions.
- `digits/` - Class PNG images (`<digit>-<groupID>-<memberID>.png`).
- `screenshots/` - Terminal and demo execution screenshots.

## Running

```bash
python data_loader.py
python train.py
python evaluate.py
python demo.py
```
