# Failure analysis

What did not work (or is less certain than it looks), why I think so, and what would be needed to resolve it.
Every number comes from the run logs in `runs/` or the tables in `results/`; the log file is named for each.
Single seed (0) throughout. One test accuracy has about +/-0.8 points of sampling error and a difference of two
accuracies about +/-1.1 points (see `results/results.md` and `results/ablation.md`).

## 1. LoRA at learning rate 1e-2 collapsed to chance

![Validation accuracy per epoch at three learning rates](lr_curves.png)

**What happened.** In the learning-rate grid (LoRA on query + value, r = 8, validation only), lr = 1e-2 reached
19.02% validation accuracy after epoch 1 and then collapsed: from epoch 2 to 20 it stayed at 0.99-2.61%, where chance
is 1% (1 of 100 classes). Its validation loss sat at 4.49-4.68, about ln(100) = 4.61, which is the loss of a model
that gives every class the same probability. The training loss went to the same level (4.68 in epoch 3), so the model
stopped fitting even the training images. Log: `runs/grid/lora_r8_lr0.01.json`.

**Why I think it happened.** The collapse happened in epoch 2, while warmup was raising the learning rate from 0.005
to its 1e-2 peak (warmup = the first 210 of 2,100 steps, which is the end of epoch 2). The same model and data train
fine at 1e-3 and 3e-3, and epoch 1 (while the rate was still low) was learning, so the step size is what broke it:
the updates became too large and pushed the weights into a state where the outputs are nearly uniform. This is an optimization failure, not overfitting,
because training accuracy fell too (0.78% in epoch 3). It never recovered; accuracy rose only to 2.43% by epoch 20
as the cosine schedule brought the rate down.

**What would resolve it.** Nothing in the final results depends on it: the validation grid did its job and picked
3e-3 (68.41%) over 1e-3 (64.78%). To pin down the exact cause, per-step logging of the loss and gradient size during
epoch 2 would show the moment it diverged, and gradient clipping is the usual guard against it. It is also why every
method got its own learning-rate grid: one shared rate would have broken some method.

## 2. Above r = 8, the test accuracies go down as the rank goes up, but this is noise

**What happened.** On test, r = 16 > r = 32 > r = 64: 69.37%, 68.80%, 68.44%. Read literally, more rank would hurt.

**Why I think it is noise.** The largest of these gaps, r = 16 minus r = 64 = 0.93 points, is smaller than the
+/-1.1-point error of a difference (0.8x). On validation the same three runs come out in the opposite order:
69.01% < 69.49% < 69.79%. A real effect would be unlikely to flip sign between two splits of the same size. So the
supported claim is "the curve is flat above r = 8", not "larger ranks are worse". Logs: `runs/final/lora_r16_lr0.003.json`,
`runs/final/lora_r32_lr0.003.json`, `runs/final/lora_r64_lr0.003.json`.

**What would resolve it.** Measuring the seed-to-seed spread (more seeds) or a larger test set. With one seed and
3,333 test images, differences under about 1 point cannot be told apart.

## 3. The flatten point is r = 8, but r = 4 misses the threshold by only 0.10 points

**What happened.** The flatten point is defined as the smallest rank within 2 points of r = 64 on test. r = 8 is
0.12 points below r = 64, so it qualifies easily. r = 4 is 2.10 points below, so it misses by 0.10 points.

**Why this matters.** 0.10 points is far smaller than the noise (the error of the r = 4 vs. r = 64 difference is about
+/-1.15 points), so on another seed the flatten point could just as well come out as r = 4. On validation the
picture is clearer: r = 4 is 3.15 points below r = 64 and r = 8 is 1.38 below, which gives the same flatten point,
r = 8. (Validation accuracy is the best of 20 epochs and was used to choose that epoch, so it is slightly optimistic,
but equally so for every rank.) The honest summary is "the curve flattens around r = 4-8". The hypothesis
(flatten point at most 8) is supported either way, because r = 4 would also satisfy it. It would only have
failed if r = 8 were more than 2 points below r = 64.

**What would resolve it.** More seeds, to see on which side of the threshold r = 4 usually falls. A single threshold
on a single seed gives a fuzzy answer near the cut-off; the curve itself is the stronger evidence.

## 4. LoRA on query + value levels off 5-6 points below full fine-tuning

**What happened.** From r = 8 to r = 64 the trainable parameters grow 6.5x (371,812 to 2,436,196), but test accuracy
stays at 68.3-69.4%, 5.3-6.4 points below full fine-tuning (74.71%). More rank on query + value does not close the gap.
Logs: `runs/final/`.

**Why I think so.** The placement ablation points to *where* the adapters go as part of the reason. With about the same
number of trainable parameters, LoRA on all linear layers at r = 8 (1,404,004 params) scored 71.35% on test vs. 68.80%
for query + value at r = 32 (1,256,548 params). That closes about 2.5 of the 5.9 points to full fine-tuning
(`results/ablation.md`, `runs/ablation/lora_all_r8_lr0.003.json`). The gap is 2.3x its standard error on test, but only
0.5x on validation (+0.51 points), so all-linear is ahead but the size of its lead is uncertain. The extra 12%
parameters do not explain it: query + value at r = 64 has 1.7x more parameters than the all-linear run and scores
lower (68.44%). About 3.4 points remain even for all-linear LoRA. Full fine-tuning can also change weights that LoRA
leaves frozen (patch embedding, LayerNorms, biases) and can make updates of any rank. I did not test which of these matters.
One more caveat: all LoRA runs reuse the learning rate tuned on query + value at r = 8, which may not be the best rate
for the other configurations (`config.py` explains why it was reused).

**What would resolve it.** Runs that move one thing at a time, for example LoRA on the MLP layers only, to separate
"which layers" from "how many layers". These were not part of the plan.

## 5. Every run overfits the 3,334 training images

![Train vs. validation accuracy per epoch](train_val_gap.png)

**What happened.** At the best epoch, LoRA and full fine-tuning fit the training images almost completely (training
accuracy 95.9-99.6%) while validation accuracy is 62.6-74.5%. The train minus validation gap is 33.3 points for
r = 1, 30.7 for r = 8, 29.7 for r = 64 and 25.1 for full fine-tuning (figure above). Head-only, which is not in the
figure, has the largest gap: 90.6% train vs. 41.9% validation, 48.7 points (`runs/final/head_lr0.03.json`, epoch 18).

**Why I think it happened.** 3,334 images is about 33 per class, so every method can memorize the training set. The
methods differ in how well they *generalize*, not in how well they *fit*. The gap shrinks as the number of trainable
parameters grows (77K, 114K, 372K, 2.4M, 86M), the opposite of "more parameters means more overfitting". My
explanation (not tested separately): methods that can change more of the pretrained features learn features that also
work on new aircraft images, instead of memorizing with a fixed feature set. The overfitting
did not make validation accuracy fall late in training: every final run had its best epoch between 17 and 20.
Training accuracy is measured during each epoch on augmented images, so the gap on clean training images is, if
anything, slightly larger.

**What would resolve it.** More training data. Many papers train on train + validation (6,667 images), which also
explains why my absolute accuracies are lower than published numbers. This project keeps validation separate so that
learning rates and epochs are never chosen on test.
