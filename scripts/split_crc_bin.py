import os
import shutil
import argparse
import random
from pathlib import Path
from tqdm import tqdm

def copy_images(src_dir, dest_dir, split_ratios):
    """
    Split NORM and TUM images from CRC dataset into train, val, test folders.
    """
    classes = ["NORM", "TUM"]
    for cls in classes:
        src_class_path = Path(src_dir) / cls
        images = list(src_class_path.glob("*.tif")) + list(src_class_path.glob("*.png")) + list(src_class_path.glob("*.jpg"))
        random.shuffle(images)

        n_total = len(images)
        n_train = int(split_ratios[0] * n_total)
        n_val = int(split_ratios[1] * n_total)
        n_test = n_total - n_train - n_val

        splits = {
            "train": images[:n_train],
            "val": images[n_train:n_train+n_val],
            "test": images[n_train+n_val:]
        }

        for split_name, img_list in splits.items():
            dest_path = Path(dest_dir) / split_name / cls
            dest_path.mkdir(parents=True, exist_ok=True)

            for img in tqdm(img_list, desc=f"{cls} → {split_name}", ncols=80):
                shutil.copy(img, dest_path / img.name)

        print(f"\n {cls}: train={n_train}, val={n_val}, test={n_test} (total={n_total})")


def main():
    parser = argparse.ArgumentParser(description="Split CRC dataset into train/val/test for binary classification")
    parser.add_argument("--src", required=True, help="Path to original CRC dataset (e.g., CRC-VAL-HE-7K)")
    parser.add_argument("--dest", required=True, help="Destination folder (e.g., ./data)")
    parser.add_argument("--train", type=float, default=0.8)
    parser.add_argument("--val", type=float, default=0.1)
    parser.add_argument("--test", type=float, default=0.1)
    args = parser.parse_args()

    random.seed(42)
    copy_images(args.src, args.dest, (args.train, args.val, args.test))

    print(f"\n Splitting complete! Data saved to {args.dest}")


if __name__ == "__main__":
    main()
