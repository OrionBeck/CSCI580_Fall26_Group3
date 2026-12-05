# Presentation Speaker Notes & Slide Guide (18 min total)

## Slide 01: Handwritten Digit Recognition with a Feedforward MLP
Speaker 1 (approx. 45s): Introduce Group 3 members and headline accuracy on MNIST and the class dataset.

## Slide 02: Problem Setup & Class Dataset Audit
Speaker 1 (approx. 1m15s): Explain the dataset splits and the real formatting/contrast anomalies discovered when auditing the 280 class PNGs.

## Slide 03: Final Feedforward MLP Architecture
Speaker 1 (approx. 1m15s): Walk through the 4 Linear layers, neuron counts, BatchNorm + GELU blocks, and total parameter count (569,226).

## Slide 04: Code Walkthrough: ProjectDataLoader & MNIST Alignment
Speaker 1 -> Speaker 2 handoff (approx. 1m30s): Walk through the 4 alignment steps in data_loader.py and why MLPs need consistent 20x20 center-of-mass geometry.

## Slide 05: Training & Validation Loss Evaluation
Speaker 2 (approx. 1m): Compare convergence speed and validation loss between 1-layer SGD, unaugmented 3-layer AdamW, and augmented 3-layer MLP.

## Slide 06: Iterative Progression & Hyperparameter Tuning
Speaker 2 (approx. 1m15s): Highlight that architecture tuning helped MNIST, while training augmentation + test alignment closed the 35-point gap on student digits.

## Slide 07: Testing Results: Confusion Matrices
Speaker 2 (approx. 1m): Contrast the 10,000 MNIST confusion matrix with the 280 class digits confusion matrix (only 7 total errors).

## Slide 08: Per-Digit Precision, Recall, and F1-Score
Speaker 2 -> Speaker 3 handoff (approx. 1m): Point out per-digit F1 consistency across 0-9 and why digit 1 had lower recall.

## Slide 09: Accuracy Comparison Across All 11 Project Groups
Speaker 3 (approx. 1m): Walk through per-group accuracy across Groups 1-11, highlighting Group 3 at 30/30 and huge gains on Groups 1, 8, and 9.

## Slide 10: Analysis: What Works, What Fails, and Why
Speaker 3 (approx. 1m15s): Diagnose the exact 7 misclassified images shown on the bottom row and explain why MLP template matching struggles with serifed 1s and broken 6s.

## Slide 11: Model Internals: Learned Weights & Hidden Activations
Speaker 3 (approx. 45s): Explain what the 512 first-layer neurons learned spatially and how the 128-neuron final hidden layer separates digits.

## Slide 12: Live Demonstration & Key Takeaways
Speaker 3 (approx. 3m demo + 3m Q&A): Transition directly to running python demo.py to draw live digits and sample Group 3 / class PNGs.
