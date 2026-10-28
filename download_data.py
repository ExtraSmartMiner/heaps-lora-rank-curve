"""
=====================================================================================================
download_data.py  --  DOWNLOAD FGVC-AIRCRAFT AND CHECK THE OFFICIAL SPLITS
=====================================================================================================
WHAT IT DOES
    1. Downloads FGVC-Aircraft (fgvc-aircraft-2013b.tar.gz, ~2.75 GB) from the official Oxford
       VGG website and extracts it into data/fgvc-aircraft-2013b/. torchvision handles the download.
       If the folder already exists, nothing is downloaded again.
    2. Loads the train / val / test splits and checks they have the official sizes
       (3,334 / 3,333 / 3,333 images, 100 classes).

RUN
    python download_data.py

LICENSE
    The dataset is released by its authors for non-commercial research use only.
    Maji et al., "Fine-Grained Visual Classification of Aircraft", arXiv:1306.5151, 2013.
=====================================================================================================
"""
from torchvision.datasets import FGVCAircraft

import config

# The official split sizes published with the dataset.
EXPECTED_SIZES = {"train": 3334, "val": 3333, "test": 3333}


def main():
    for split, expected in EXPECTED_SIZES.items():
        # download=True: fetch + extract the archive the first time, skip if it is already there.
        # annotation_level="variant": the 100-class labels used in this project.
        dataset = FGVCAircraft(root=config.DATA_DIR, split=split, annotation_level="variant", download=True)

        print(f"{split:5s}: {len(dataset):,} images, {len(dataset.classes)} classes")
        assert len(dataset) == expected, f"{split} split has {len(dataset)} images, expected {expected}"
        assert len(dataset.classes) == config.NUM_CLASSES

    print(f"OK: FGVC-Aircraft is ready in {config.DATA_DIR}/")


if __name__ == "__main__":
    main()
