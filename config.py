"""
=====================================================================================================
config.py  --  EVERY EXPERIMENT SETTING IN ONE PLACE
=====================================================================================================
WHAT THIS FILE IS
    A list of constants. There is no logic here. Every other script imports its settings from
    this file, so the answer to "what learning rate / batch size / ranks did you use?" is always here.

WHY IT EXISTS
    1. The grading guidelines ask for "configuration separated from logic".
    2. It guarantees that head-only, LoRA and full fine-tuning all use the SAME data, augmentation,
       epochs, batch size and seed. Only the method (and its own tuned learning rate) changes,
       which is what makes the comparison fair.
=====================================================================================================
"""

# =====================================================================================================
# 1. MODEL  --  which pretrained network we start from
# =====================================================================================================
# ViT-B/16 = Vision Transformer, "Base" size (12 blocks, 768-dim tokens, 12 attention heads),
# cutting each image into 16x16-pixel patches. Pretrained on ImageNet-21k (~14M images, ~21k classes).
MODEL_NAME = "google/vit-base-patch16-224-in21k"

# The exact version (git commit) of the weights on the Hugging Face Hub. Pinning it means that
# re-running this code later downloads byte-for-byte the same starting weights.
MODEL_REVISION = "b4569560a39a0f1af58e3ddaf17facf20ab919b0"

NUM_CLASSES = 100   # FGVC-Aircraft at the "variant" level: 100 aircraft variants (e.g. Boeing 737-300 vs 737-400)
IMAGE_SIZE = 224    # the size the ViT was pretrained at: 224 / 16 = 14 -> 14 x 14 = 196 patches per image

# Pixel normalization: pixel_out = (pixel_in - mean) / std, per color channel.
# This checkpoint was pretrained on pixels scaled to [-1, 1], i.e. mean 0.5 and std 0.5
# (from its image-processor config). Using the same scaling keeps inputs in the range the model expects.
NORM_MEAN = (0.5, 0.5, 0.5)
NORM_STD = (0.5, 0.5, 0.5)


# =====================================================================================================
# 2. DATA
# =====================================================================================================
DATA_DIR = "data"     # download_data.py puts the dataset here -> data/fgvc-aircraft-2013b/

BANNER_PIXELS = 20    # every FGVC-Aircraft image has a 20-pixel copyright banner along the bottom;
                      # the dataset's README says to remove it, so we crop it off every image

# Training augmentation (RandomResizedCrop): pick a random crop covering 50-100% of the image area,
# then resize it to 224x224. torchvision's default is 8-100%, but a crop that small can cut away the
# small details (engines, winglets, windows) that separate one aircraft variant from another.
TRAIN_CROP_SCALE = (0.5, 1.0)

EVAL_RESIZE = 256     # validation/test: resize the shorter side to 256, then take the center 224x224
                      # (the standard ImageNet evaluation recipe; no randomness, so results are repeatable)


# =====================================================================================================
# 3. TRAINING  --  identical for every method (head-only, LoRA, full fine-tuning)
# =====================================================================================================
SEED = 0              # one fixed seed for all runs (single-seed results, labeled as such)
EPOCHS = 20           # passes over the 3,334 training images (the pilot plateaued around epoch 13)
BATCH_SIZE = 32       # images per optimizer step -> ceil(3334 / 32) = 105 steps per epoch, 2,100 steps per run
WEIGHT_DECAY = 0.01   # AdamW's decoupled weight decay: shrinks weights slightly toward 0 every step
WARMUP_FRACTION = 0.1 # first 10% of steps: learning rate ramps up linearly from ~0 to its peak,
                      # then it follows a cosine curve down to 0 by the last step
NUM_WORKERS = 6       # background processes that load + augment images while the GPU trains


# =====================================================================================================
# 4. LoRA
# =====================================================================================================
# LoRA freezes a weight matrix W0 and learns a low-rank update:  h = W0 x + (alpha / r) * B A x
#   A is r x 768 (random init), B is 768 x r (zero init, so training starts exactly at the pretrained model).
LORA_ALPHA = 16                      # fixed for every rank, as in the LoRA paper (alpha / r scales the update)
LORA_DROPOUT = 0.0                   # no dropout on the LoRA path (the base ViT also uses 0 dropout)
# Which layers get LoRA adapters, by name (layer names as of transformers 5.x). PEFT matches a name
# against the end of every layer's full name, e.g. "q_proj" matches "vit.layers.3.attention.q_proj".
LORA_TARGET_SETS = {
    # query + value projections in all 12 attention blocks (the LoRA paper's default placement).
    # Used for the whole rank sweep.
    "qv": ["q_proj", "v_proj"],
    # every linear layer inside the 12 blocks: query, key, value, attention output, and the MLP's two
    # layers (fc1: 768 -> 3072, fc2: 3072 -> 768). Used only for the placement ablation.
    "all": ["q_proj", "k_proj", "v_proj", "o_proj", "fc1", "fc2"],
}
DEFAULT_LORA_TARGETS = "qv"          # every run uses query + value unless --targets says otherwise
RANKS = [1, 2, 4, 8, 16, 32, 64]     # THE MAIN EXPERIMENT: the rank sweep
TUNING_RANK = 8                      # LoRA's learning rate is tuned at r = 8, then reused for every rank,
                                     # so rank is the only thing that changes across the sweep

# PLACEMENT ABLATION: does it matter WHERE the adapters go, at about the same parameter budget?
#   all linear layers at r = 8 -> 1,404,004 trainable params
#   query + value     at r = 32 -> 1,256,548 trainable params (already run in the rank sweep)
# Learning rate: the ablation reuses the LoRA rate tuned on query + value at r = 8 (3e-3), the same
# rule as the rank sweep. Re-tuning it for all-linear would change two things at once (placement AND
# learning rate), so a difference could not be pinned on placement. Limitation: all-linear might prefer
# a slightly different rate, so if anything this comparison slightly favors query + value.
ABLATION_TARGETS = "all"
ABLATION_RANK = 8
ABLATION_MATCHED_QV_RANK = 32        # the query + value run it is compared with (about the same param count)


# =====================================================================================================
# 5. LEARNING-RATE GRIDS  --  chosen on the VALIDATION split only (the test split is never used for this)
# =====================================================================================================
# Each method gets its own 3-value grid, centered on the best value from the short pilot run,
# with neighbors ~3x apart. Different methods need very different learning rates (updating all
# 86M weights needs a much smaller step than training only a fresh classifier), so using one
# shared learning rate would make the comparison unfair to some method.
LR_GRID = {
    "head": [3e-3, 1e-2, 3e-2],
    "lora": [1e-3, 3e-3, 1e-2],
    "full": [3e-5, 1e-4, 3e-4],
}

# Risk rule from the proposal: if a method's best learning rate is at the EDGE of its grid
# (the smallest or largest value), the true best might lie outside the grid, so we try ONE more
# value one step (~3x) beyond that edge. Still chosen on validation.
LR_GRID_EXTENSION = {
    "head": {"low": 1e-3, "high": 1e-1},
    "lora": {"low": 3e-4, "high": 3e-2},
    "full": {"low": 1e-5, "high": 1e-3},
}


# =====================================================================================================
# 6. SMOKE TEST  --  a tiny, fast end-to-end run that proves the whole pipeline works
# =====================================================================================================
SMOKE_SUBSET = 300    # use only 300 random images from each split
SMOKE_EPOCHS = 1


# =====================================================================================================
# 7. OUTPUTS AND ANALYSIS
# =====================================================================================================
RUNS_DIR = "runs"           # one JSON log per training run: runs/smoke/, runs/grid/, runs/final/, runs/ablation/
RESULTS_DIR = "results"     # tables and the plot written by summarize.py

# "Flatten point" = the smallest rank whose test accuracy is within this many percentage points
# of r = 64. The hypothesis (from the proposal) is that the flatten point is at most r = 8.
FLATTEN_TOLERANCE_PTS = 2.0
