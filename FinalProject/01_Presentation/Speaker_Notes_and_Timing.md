# Presentation Speaker Notes & Slide Guide (18 min total)

## Slide 01: Handwritten Digit Recognition with a Feedforward MLP
Speaker 1 (~40s):
- Morning everyone, we're Group 3: Erik Siemsen, Logan Roche, and Orion Beck.
- For our final project we built a handwritten digit classifier in PyTorch using only a feedforward Multilayer Perceptron (MLP), so dense Linear layers only with no convolutions or pooling.
- Out of the box, basic MLPs drop off pretty hard on student handwriting. After 5 iterations of tuning and input alignment, our final model hit 99.25% on the 10,000 MNIST test images, 97.50% (273/280) on the class dataset, and 30/30 (100%) on Group 3.

## Slide 02: Problem Setup & Class Dataset Audit
Speaker 1 (~1m 15s):
- We split the 60,000 MNIST training set into 50,000 training and 10,000 validation images (seed 42) so we could tune hyperparameters without touching the 10,000 official MNIST test set.
- All 280 class PNGs from Groups 1-11 were held out strictly for testing and never used during training.
- When we looked through the class folder to see why early runs missed so many images, we found a bunch of formatting differences:
  * 90 files were saved as 3-channel RGB or 4-channel RGBA instead of 1-channel grayscale.
  * Group 7 Member 3 uploaded 117x117 images and Group 10 Member 1 uploaded 24x24 instead of 28x28.
  * Group 8 Member 3 drew black ink on a white background (opposite of MNIST), and Group 9 Member 3 had faint 1px lines maxing out at 111 out of 255.
- On the right, top row shows raw uploads (where 0 got predicted as 5 and 4 as 9), and bottom row shows the same images after cleanup.

## Slide 03: Final Feedforward MLP Architecture
Speaker 1 (~1m 10s):
- Here is our final network: we flatten the 28x28 image into 784 pixel inputs, pass them through 3 hidden layers of 512, 256, and 128 neurons, and output 10 logits for digits 0-9.
- Total size is 4 Linear layers, 896 hidden neurons, and 566,528 linear weights (569,226 total trainable parameters including biases and BatchNorm).
- Each hidden block uses Linear + BatchNorm1d + GELU:
  * BatchNorm1d keeps activation scales steady between layers so training stays stable across 4 dense layers.
  * GELU is a smooth version of ReLU (curves near zero instead of a hard cutoff) and beat ReLU by ~0.1-0.2% on validation.
- Trained with Cross-Entropy loss, AdamW (lr = 0.0012, weight_decay = 1e-4), batch size 128, and Cosine learning rate decay over 22 epochs (~103 seconds total, vs ~14s for the 1-layer baseline).

## Slide 04: Code Walkthrough: ProjectDataLoader & MNIST Alignment
Speaker 1 -> Speaker 2 handoff (~1m 25s):
- For our code walkthrough we picked enhance_digit() in data_loader.py since these ~20 lines gave us our biggest gain on student digits.
- Unlike a CNN that slides filters across the image, an MLP ties each of the 784 pixel indices to fixed weights. Shifting a digit just a few pixels left or right hits different weights.
- Original MNIST images aren't stretched edge-to-edge across 28x28: each digit's bounding box is fit into a 20x20 inner box and shifted so its ink center of mass sits at pixel (13.5, 13.5).
- Our 4 steps apply that same MNIST framing (pure preprocessing, no extra learned weights):
  1. Check border median and image mean; if the background is white like Group 8, invert it (255 - pixel).
  2. Subtract the 10th-percentile background floor and stretch faint ink up to 255 (fixes Group 9).
  3. Crop the ink bounding box, resize the longest side to 20 pixels, and lightly dilate ultra-thin 1px strokes so resizing doesn't erase them.
  4. Paste into 28x28 centered by center of mass, then run Task 3's ToTensor() and Normalize(0.5, 0.5) to map pixels into [-1, 1].
- Using the exact same saved checkpoint, turning alignment on raised class accuracy from 88.57% to 97.50%. Handing off to Speaker 2 for training and evaluation.

## Slide 05: Training & Validation Loss Evaluation
Speaker 2 (~1m 00s):
- We evaluated on the 10,000 validation split after every epoch to track overfitting.
- Comparing the three runs on the left:
  * Iter 1 (grey, 1-layer SGD) converged slowly and topped out around 94.6% validation accuracy.
  * Iter 3 (blue, 3-layer AdamW without augmentation) drove training loss close to zero, but validation loss stalled after epoch 10 as it started memorizing clean MNIST digits.
  * Iter 4/5 (green, final model) added random training augmentation: +/-12 deg rotation, 8% shift, +/-12% scale, and stroke-width jitter.
- Green's training loss stays slightly higher than blue's because warped training batches are harder than clean validation images, which prevented late overfitting and reached 99.31% validation accuracy (0.0238 val loss).

## Slide 06: Iterative Progression & Hyperparameter Tuning
Speaker 2 (~1m 15s):
- Left chart shows accuracy across all 5 iterations:
  * Iter 1 hit 95.1% on MNIST test, but dropped to 62.1% on the class digits.
  * Iter 2 and Iter 3 moved up to 3 layers with BatchNorm, GELU, and AdamW, pushing MNIST to 98.6% while class digits only reached 75.7%.
  * Iter 4 (+augmentation) jumped class accuracy to 88.9%, and Iter 5 (+20x20 alignment) brought it to 97.5%.
- Right chart shows our 7-run hyperparameter sweep (H1-H7) across layer sizes, ReLU vs GELU, learning rate, and Dropout.
- We chose H4 ([512, 256, 128], GELU, lr = 0.0012, drop = 0.0) even though H6 scored slightly higher on class digits (98.2%), because picking by class accuracy would be peeking at the test set. H4 had the best MNIST validation accuracy (99.31%).
- 0.0 Dropout beat 0.2 Dropout here because augmentation and BatchNorm already regularized the network.

## Slide 07: Testing Results: Confusion Matrices
Speaker 2 (~1m 00s):
- Confusion matrices: diagonal cells are correct predictions and off-diagonal cells are mix-ups.
- Left (10,000 MNIST test images): 99.25% accuracy (75 misses total). Most common errors are 9 predicted as 4 (6 cases) and 5 predicted as 3 (5 cases).
- Right (280 class digits): 97.50% accuracy (273/280 right, 7 misses total). The 1.75% difference vs MNIST comes from mouse/stylus drawing styles, and digits 0, 2, 3, 4, 7, and 8 had zero false negatives.

## Slide 08: Per-Digit Precision, Recall, and F1-Score
Speaker 2 -> Speaker 3 handoff (~1m 00s):
- Per-digit breakdown using Precision (how often a predicted label is right), Recall (how many true examples of that digit we caught), and F1-score (harmonic mean of both).
- Macro-F1 reached 0.9925 on MNIST and 0.9750 on the class set, with digits 0, 3, and 8 hitting 100% on Precision, Recall, and F1.
- Digit 1 had 100% precision (zero false positives) but 89.3% recall (94.3% F1) because 3 serifed 1s got misclassified as 2 or 7. Handing off to Speaker 3 for group results, error cases, and the demo.

## Slide 09: Accuracy Comparison Across All 11 Project Groups
Speaker 3 (~1m 00s):
- Grey bars show raw uploaded PNG accuracy and green bars (red for Group 3) show accuracy after alignment across Groups 1-11.
- 6 of the 11 groups reached 100% after alignment: Groups 3, 5, 6, 8, 9, and 11.
- Group 3 got 30/30 on raw PNGs too since our Part 1 exports were already centered white-on-black 28x28 images.
- Biggest alignment gains came on Group 8 (+36.7%, white background fix), Group 1 (+23.3%, small off-center digits), and Group 9 (+20.0%, faint strokes).
- Group 7 was the only dip (30/30 raw to 29/30 aligned) because cropping 5-7-3.png tightly made its closed top loop resemble a 9 (42% confidence).

## Slide 10: Analysis: What Works, What Fails, and Why
Speaker 3 (~1m 15s):
- Bottom row shows all 7 missed images out of 280 on the aligned class set.
- First three misses (1-10-1, 1-2-2, 1-4-2) are 1s drawn with a top hook and wide flat base.
- Most MNIST training 1s are plain vertical strokes. Because an MLP weights fixed (x, y) pixel positions across the full 28x28 grid instead of scanning local corners like a CNN, a top hook plus a horizontal bottom bar activates weights learned for 2 or 7.
- Remaining four misses: a stroke gap in 6-1-2 looks like a 2, a tiny bottom loop in 6-1-3 looks like a 4, and 5-7-3 / 9-1-2 sit close to 9 and 4.

## Slide 11: Model Internals: Learned Weights & Hidden Activations
Speaker 3 (~45s):
- Quick look at what the hidden layers learned:
  * Left: 24 neurons from Hidden Layer 1 reshaped back into 28x28 weight maps. Red (+) marks where ink excites the neuron and blue (-) marks where ink suppresses it, showing clear curve, loop, and diagonal detectors.
  * Center & Right: average 128-unit final hidden layer activations per digit, plus a 2D PCA projection of 2,500 test samples (capturing 29.7% variance in just 2 out of 128 axes). Clusters separate cleanly except 4 and 9 sitting next to each other due to shared top loops and stems.

## Slide 12: Live Demonstration & Key Takeaways
Speaker 3 (~30s wrap-up + 3m demo + 3m Q&A):
- Takeaway: under a strict MLP-only rule, combining training augmentation with 20x20 center-of-mass alignment brought class accuracy from 62.14% up to 97.50%.
- To fix the remaining 7 misses without leaving MLPs, we would add synthetic serifed 1s (top hook + bottom bar) during training and average predictions over small +/-1 px shifts at test time.
- Switching to demo.py for the 3-minute demo:
  1. Draw an off-center digit in the corner of the 280x280 pad to show the 28x28 aligned preview centering it live with ~99% softmax confidence.
  2. Take a couple live digit requests from the room.
  3. Load sample class PNGs: a Group 3 digit, a Group 8 white-background file auto-inverting live, and 1-2-2.png (serifed 1) to show the softmax bar splitting toward 2.
  4. Open for questions.
