"""
=====================================================================================================
data.py  --  LOAD FGVC-AIRCRAFT AND TURN IMAGES INTO MODEL-READY TENSORS
=====================================================================================================
WHAT HAPPENS TO ONE IMAGE
    JPEG file
      -> open as RGB
      -> cut off the 20-px copyright banner at the bottom
      -> TRAIN:      random crop (50-100% of the area), resized to 224x224, random left-right flip
         VAL / TEST: resize shorter side to 256, take the center 224x224 (no randomness)
      -> tensor with values in [0, 1]
      -> normalize to [-1, 1]  (the pixel range this ViT was pretrained on)
      -> into the model

THE THREE SPLITS (official, from the dataset authors; no image appears in more than one split)
    train (3,334 images) -> the only images the model learns from
    val   (3,333 images) -> used to pick the learning rate and the best epoch
    test  (3,333 images) -> used ONCE per final configuration, at the very end

FAIRNESS
    Every method (head-only, LoRA at every rank, full fine-tuning) gets exactly the same images,
    transforms and normalization from this file. Nothing here depends on the method.
=====================================================================================================
"""
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import FGVCAircraft

import config


# =====================================================================================================
# 1. IMAGE LOADING  --  open an image file and remove the copyright banner
# =====================================================================================================
def load_without_banner(path):
    """Open one image as RGB and crop off the copyright banner along its bottom edge.

    The banner is text, not aircraft. If we left it in, the model could waste capacity on it
    (or pick up a spurious cue). The dataset README explicitly asks users to remove it.
    """
    image = Image.open(path).convert("RGB")
    width, height = image.size
    # PIL crop box = (left, top, right, bottom): keep everything except the bottom 20 rows.
    return image.crop((0, 0, width, height - config.BANNER_PIXELS))


# =====================================================================================================
# 2. TRANSFORMS  --  augmentation for training, a fixed resize + crop for evaluation
# =====================================================================================================
def build_transforms(train):
    """Return the image -> tensor pipeline for training (train=True) or evaluation (train=False)."""
    # Last two steps, shared by both pipelines:
    #   ToTensor:  PIL image (H x W x 3, values 0-255) -> float tensor (3 x H x W, values 0-1)
    #   Normalize: (x - 0.5) / 0.5 per channel -> values in [-1, 1]
    to_normalized_tensor = [
        transforms.ToTensor(),
        transforms.Normalize(config.NORM_MEAN, config.NORM_STD),
    ]

    if train:
        # Data augmentation: every epoch the model sees a slightly different version of each image,
        # which makes it harder to memorize the 3,334 training images (reduces overfitting).
        return transforms.Compose([
            # Pick a random rectangle covering 50-100% of the image (random aspect ratio 3/4 to 4/3),
            # and resize it to 224x224.
            transforms.RandomResizedCrop(config.IMAGE_SIZE, scale=config.TRAIN_CROP_SCALE),
            # Mirror left-right with probability 0.5 (a mirrored plane is still the same variant).
            transforms.RandomHorizontalFlip(),
            *to_normalized_tensor,
        ])

    # Evaluation: deterministic, so the same image always gives the same tensor.
    return transforms.Compose([
        transforms.Resize(config.EVAL_RESIZE),        # shorter side -> 256 px (keeps the aspect ratio)
        transforms.CenterCrop(config.IMAGE_SIZE),     # the middle 224x224
        *to_normalized_tensor,
    ])


# =====================================================================================================
# 3. DATALOADER  --  batches of (images, labels) for one split
# =====================================================================================================
def make_loader(split, batch_size, num_workers, seed, subset=None, data_dir=config.DATA_DIR):
    """Build a DataLoader for one split: "train", "val" or "test".

    split       which official split to read
    batch_size  images per batch
    num_workers background processes that load/augment images (0 = load in the main process)
    seed        makes the shuffling order and the random augmentations reproducible
    subset      if given, use only this many randomly chosen images (for the smoke test)
    """
    is_train = (split == "train")

    # torchvision's FGVCAircraft reads the official split list (e.g. images_variant_train.txt)
    # and returns (image, label) pairs, where label is an integer 0-99.
    dataset = FGVCAircraft(
        root=data_dir,
        split=split,
        annotation_level="variant",            # 100 variant classes
        transform=build_transforms(is_train),  # augmentation only for training
        loader=load_without_banner,            # our image loader that removes the banner
    )

    if subset is not None:
        # Smoke test only: a random (but seeded, so always the same) subset of the images.
        picker = torch.Generator().manual_seed(seed)
        indices = torch.randperm(len(dataset), generator=picker)[:subset].tolist()
        dataset = Subset(dataset, indices)

    # This generator controls (a) the shuffling order of the training set each epoch and
    # (b) the random seed handed to each worker process, which drives the random crops/flips.
    # (With num_workers=0 the crops/flips use PyTorch's global random generator instead,
    # which train.py seeds at startup.) Either way the data stream is identical on every re-run.
    generator = torch.Generator().manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,                         # shuffle training data every epoch; keep eval order fixed
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),     # page-locked memory -> faster copies to the GPU
        persistent_workers=num_workers > 0,       # keep workers alive between epochs (worker startup is
                                                  # slow on Windows, ~45 s, so we only pay it once per loader)
        generator=generator,
    )
