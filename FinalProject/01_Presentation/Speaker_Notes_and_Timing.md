# Presentation Speaker Notes & Slide Guide (18 min total)

## Slide 01: Handwritten Digit Recognition with a Feedforward MLP
Speaker 1 (~40s) - Talking Points:
- Morning everyone, we're Group 3: Erik Siemsen, Logan Roche, and Orion Beck.
- Our goal was to recognize handwritten digits in PyTorch using only a feedforward Multilayer Perceptron (MLP), meaning standard dense layers with no convolutions or pooling.
- Basic MLPs usually drop off hard on real student handwriting, so our focus was getting strong generalization: we finished at 99.25% on MNIST test, 97.50% (273/280) across the class dataset, and 30/30 (100%) on Group 3.

## Slide 02: Problem Setup & Class Dataset Cleanup
Speaker 1 (~1m 15s) - Talking Points:
- We trained and tuned strictly on MNIST, keeping all 280 student images completely untouched until final testing.
- When our first baseline struggled on the class folder, we opened the actual PNG files and saw why:
  * Everyone was supposed to upload 28x28 white-on-black grayscale digits, but 90 files were RGB or RGBA color images, and two sets weren't even 28x28.
  * One student drew black ink on a bright white background (completely inverted from MNIST), and another used super faint pencil strokes that looked almost black to the model.
- On the right, top row shows raw uploads getting misread (0 guessed as 5, 4 guessed as 9), and bottom row shows those exact same files after our cleanup function.

Technical Details (if asked):
- MNIST split: 50,000 train / 10,000 validation (random seed 42) / 10,000 official test.
- Specific class anomalies: 30 RGB + 60 RGBA files; Group 7 Member 3 uploaded 117x117; Group 10 Member 1 uploaded 24x24; Group 8 Member 3 had white background (mean intensity 237/255); Group 9 Member 3 had faint 1px strokes (max intensity 111/255).
- Image preprocessing is explicitly allowed by the project spec as long as the classifier itself is strictly an MLP.

## Slide 03: Final Feedforward MLP Architecture
Speaker 1 (~1m 10s) - Talking Points:
- Here is our network layout: we take a 28x28 image, unroll it into a flat list of 784 pixel values, and pass it through 3 shrinking hidden layers (512 -> 256 -> 128 neurons) down to 10 output probabilities for digits 0 through 9.
- In each hidden layer we use Batch Normalization (keeps numbers balanced from layer to layer so training stays steady) and GELU activation (a smooth curve version of ReLU that gave slightly better accuracy).
- Because it is just dense matrix math on small 28x28 images, all 22 epochs train in under 2 minutes.

Technical Details (if asked):
- Parameter breakdown: 4 Linear layers, 896 hidden neurons, 566,528 linear weights, and 569,226 total trainable parameters (including biases + BatchNorm).
- Optimizer & schedule: Cross-Entropy loss, AdamW (lr = 0.0012, weight_decay = 1e-4), batch size 128, Cosine Annealing LR schedule over 22 epochs (~103s runtime vs ~14s for 1-layer baseline).

## Slide 04: Code Walkthrough: Centering & Cleaning Digits
Speaker 1 -> Speaker 2 handoff (~1m 25s) - Talking Points:
- For our code walkthrough we picked enhance_digit() in data_loader.py because these ~15 lines gave us our biggest jump on student handwriting.
- Why does centering matter so much for an MLP? Unlike a CNN that scans small filters across the image, an MLP assigns fixed weights to each of the 784 pixel spots. Slide a digit 4 pixels to the side and it hits the wrong weights.
- Original MNIST digits were all scaled into a 20x20 inner box and centered by ink weight inside the 28x28 frame. Our 4 steps simply put student uploads into that exact same frame:
  1. Check the border pixels and flip bright white backgrounds to black.
  2. Strip background haze and brighten faint pencil strokes up to full white.
  3. Crop around the ink and resize the longest side to 20 pixels (lightly thickening ultra-thin 1px lines).
  4. Center the digit by ink weight inside 28x28.
- Using the exact same saved model weights, turning this on jumped class accuracy from 88.6% to 97.5%. Handing off to Speaker 2 for training and tuning.

Technical Details (if asked):
- Border check flips image if border median > 127 or overall mean > 127; contrast step subtracts 10th percentile floor and scales max to 255.
- Center of mass targets pixel coordinate (13.5, 13.5) inside 28x28 using bicubic resize.
- Task 3 PyTorch normalization: transforms.ToTensor() scales [0, 255] to [0, 1], then transforms.Normalize((0.5,), (0.5,)) maps [0, 1] to [-1, 1].

## Slide 05: Training & Validation Loss
Speaker 2 (~1m 00s) - Talking Points:
- After every epoch, we checked our model on 10,000 held-out validation images to make sure it was learning digit shapes rather than memorizing the training set.
- Looking at the three curves:
  * Grey (1-layer baseline) learned slowly and topped out around 94.6%.
  * Blue (3-layer without augmentation) pushed training loss near zero, but stalled after epoch 10 as it started memorizing clean MNIST digits.
  * Green (our final model) randomly tilts, shifts, scales, and varies stroke thickness on training images every epoch. That kept validation loss flat and pushed validation accuracy to 99.31%.

Technical Details (if asked):
- Why green dashed training loss sits above blue dashed training loss: augmented training batches are randomly warped (+/-12 deg rotation, 8% shift, 0.88x-1.12x scale, 3x3 morphological dilate/erode), making training harder than clean unwarped validation images.
- Best validation checkpoint: epoch 22, 99.31% val accuracy, 0.0238 Cross-Entropy val loss.

## Slide 06: Step-by-Step Progress & Model Tuning
Speaker 2 (~1m 15s) - Talking Points:
- Left chart shows our 5 steps from start to finish:
  * Step 1 got 95.1% on MNIST, which looked fine until we tested on class digits and got 62.1%.
  * Steps 2 and 3 upgraded to 3 hidden layers, getting MNIST to 98.6% while class digits stayed at 75.7%.
  * Step 4 (+training augmentation) jumped class digits to 88.9%, and Step 5 (+alignment) brought us to 97.5%.
- Right chart shows our 7 tuning runs comparing layer sizes, ReLU vs GELU, learning rate, and Dropout. We picked the green bar strictly because it scored highest on validation (99.31%), without peeking at test or class scores.

Technical Details (if asked):
- Sweep run IDs in report (H1-H7): H1=[256,128] ReLU (98.89% val), H2=[512,256,128] ReLU (99.08% val), H3=lr 3e-4 (99.01% val), H4=[512,256,128] GELU lr 0.0012 drop 0.0 (winner, 99.31% val / 97.50% class), H5=drop 0.20 (99.10% val), H6=lr 3e-3 drop 0.35 (99.09% val / 98.21% class), H7=[768,384,192] drop 0.25 (99.22% val).
- Why we didn't pick H6 (+35% Dropout) even though it got 98.21% (275/280) on class digits: selecting hyperparameters by test accuracy is test peeking; H4 won on the held-out 10,000 validation split.
- Why 0.0 Dropout beat 0.20 Dropout: augmentation + BatchNorm already regularized training, so dropping hidden units hurt slightly.

## Slide 07: Testing Results: Confusion Matrices
Speaker 2 (~1m 00s) - Talking Points:
- Here are both confusion matrices, where the dark diagonal shows right answers and off-diagonal numbers show mix-ups.
- Left (MNIST Test): 99.25% accuracy, just 75 misses out of 10,000 images, mostly sloppy 9s read as 4 (6 times) and 5s read as 3 (5 times).
- Right (Class Digits): 273 out of 280 right (97.50%), only 7 mistakes across the whole class, and zero missed samples on digits 0, 2, 3, 4, 7, and 8.

Technical Details (if asked):
- Error rates: 0.75% on MNIST Test vs 2.50% on aligned class digits (1.75% gap comes from mouse/trackpad drawing styles vs scanned pen ink).
- Exact 7 class confusions: two 1->2, one 1->7, one 5->9, one 6->2, one 6->4, one 9->4.

## Slide 08: Accuracy Breakdown by Digit (0 - 9)
Speaker 2 -> Speaker 3 handoff (~1m 00s) - Talking Points:
- Zooming in on per-digit scores (85% to 100% scale so differences are easy to see): digits 0, 3, and 8 hit a clean 100% on the class set.
- On the right chart, blue is Precision (when it guesses that digit, can we trust it?) and orange is Recall (did it catch all real copies of that digit?).
- Digit 1 had 100% Precision (never guessed 1 by mistake) but 89.3% Recall because 3 fancy student 1s got misread as 2 or 7. Passing to Speaker 3 for group results, those 7 mistakes, and the live demo.

Technical Details (if asked):
- Macro-F1: 0.9925 on MNIST Test, 0.9750 on aligned class digits (up from 0.8857 raw).
- Digit 4 had lower precision (90.0%) but 100% recall because one messy 6 and one 9 landed in column 4.

## Slide 09: Results Across All 11 Class Groups
Speaker 3 (~1m 00s) - Talking Points:
- Here is how the model did on every group in class: grey bars are raw uploaded PNGs, green bars are after cleanup, and Group 3 is highlighted in red.
- 6 out of 11 groups hit 100% after cleanup (Groups 3, 5, 6, 8, 9, and 11), including Group 3 at 30/30 on both raw and cleaned inputs.
- Biggest rescues were Group 8 (jumped from 63% to 100% once white backgrounds flipped), Group 1 (67% to 90%), and Group 9 (80% to 100% once faint lines were brightened).

Technical Details (if asked):
- Sample counts per group: 30 images for G1, G3, G4, G5, G6, G7, G8; 20 images for G2, G9, G11; 10 images for G10 (280 total).
- Why Group 3 got 100% raw: our Part 1 exports were already centered white-on-black 28x28 PNGs.
- Only group that dipped slightly: Group 7 went from 30/30 (100%) raw to 29/30 (96.7%) aligned because tight cropping on file 5-7-3.png made its closed top loop resemble a 9 (42% confidence).

## Slide 10: What Works, What Fails, and Why
Speaker 3 (~1m 15s) - Talking Points:
- Top row shows clean 99-100% predictions; bottom row shows every single mistake (all 7 out of 280) across the class.
- Three of the seven misses are digit 1s drawn with a big top hook and a wide flat bottom bar.
- Why did those fool our model? Almost all 50,000 MNIST training 1s are plain vertical sticks. Because an MLP checks fixed pixel spots like a whole-image stencil instead of tracing local corners like a CNN, a top hook plus a flat bottom line lights up the exact stencil of a 2 or 7.
- The other 4 misses are broken or tiny loops on handwritten 6s, plus a borderline 9 and 5.

Technical Details (if asked):
- Exact 7 filenames (left to right on bottom row): 1-10-1.png (1->2, 100%), 1-4-2.png (1->7, 99%), 6-1-3.png (6->4, 87%), 1-2-2.png (1->2, 85%), 6-1-2.png (6->2, 79%), 9-1-2.png (9->4, 56%), 5-7-3.png (5->9, 42%).

## Slide 11: Inside the Network: What the Layers Learned
Speaker 3 (~45s) - Talking Points:
- Quick peek inside the hidden layers so we can see what the network actually learned:
  * Left: 12 neurons from the first hidden layer reshaped back into 28x28 squares. Red areas are where that neuron wants ink, and blue areas are where ink turns it off, forming clear curve, loop, and diagonal slash detectors.
  * Right: mapping the final hidden layer down to 2D shows each digit grouping into its own color neighborhood, with lookalikes 4 and 9 sitting right next to each other.

Technical Details (if asked):
- Left shows the 12 highest L2-norm weight vectors out of the 512 units in Hidden Layer 1.
- Right runs 2D PCA on the 128-unit final hidden layer across 2,200 MNIST test images (29.7% variance captured in just 2 of 128 dimensions).

## Slide 12: Live Demonstration & Key Takeaways
Speaker 3 (~30s wrap-up + 3m Live Demo + 3m Q&A) - Talking Points:
- Wrapping up: even with a pure MLP and zero convolutions, combining training augmentation with 20x20 centering lifted student handwriting accuracy from 62.1% to 97.5%.
- If we wanted to fix those last 7 misses while keeping an MLP, we would generate training '1's with top hooks and flat bottom bars so the network learns both styles.
- Now let's switch over to demo.py for our 3-minute live demo:
  1. Draw a small digit off in the corner of the pad so everyone sees the 28x28 preview center it automatically.
  2. Take a couple digit requests from the class to draw live.
  3. Browse a few class PNGs: Group 3 sample, a white-background Group 8 image auto-flipping live, and a hooked '1' (1-2-2.png) to see the live probability bar split toward '2'.
  4. Open for questions.

Technical Details (if asked):
- Test-time shift averaging (+/-1 px translations) is another pure-MLP way to smooth out borderline errors like 5-7-3.png (42% conf) and 9-1-2.png (56% conf).
