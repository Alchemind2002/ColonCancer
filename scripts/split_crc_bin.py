import random
import shutil
from pathlib import Path
from PIL import Image
from tqdm import tqdm

# ---------- CONFIGURATION ----------
SRC_DIR = Path("/Users/shwey/Desktop/CRC-VAL-HE-7K")  # Folder with NORM & TUM
DEST_DIR = Path("/Users/shwey/Desktop/ColonCancer/ColonCancer/data")  # Destination split folder
CONVERT_TIF = True   # Convert .tif/.tiff to .png for TensorFlow
CLEAN = True          # Delete old data folder before re-creating
SPLIT = (0.8, 0.1, 0.1)   # train, val, test
SEED = 42
CLASSES = ("NORM", "TUM")
VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff"}
# -----------------------------------

def list_images(folder: Path):
    return [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS]

def copy_or_convert(src: Path, dst: Path):
    ext = src.suffix.lower()
    if CONVERT_TIF and ext in {".tif", ".tiff"}:
        dst = dst.with_suffix(".png")
        with Image.open(src) as im:
            im.convert("RGB").save(dst, format="PNG")
    else:
        shutil.copy2(src, dst)

def split_and_copy():
    random.seed(SEED)

    if CLEAN and DEST_DIR.exists():
        shutil.rmtree(DEST_DIR)

    for split in ("train", "val", "test"):
        for cls in CLASSES:
            (DEST_DIR / split / cls).mkdir(parents=True, exist_ok=True)

    for cls in CLASSES:
        src_cls = SRC_DIR / cls
        if not src_cls.exists():
            raise FileNotFoundError(f"Missing folder: {src_cls}")

        images = list_images(src_cls)
        random.shuffle(images)

        n = len(images)
        n_train = int(SPLIT[0] * n)
        n_val   = int(SPLIT[1] * n)
        n_test  = n - n_train - n_val

        splits = {
            "train": images[:n_train],
            "val":   images[n_train:n_train + n_val],
            "test":  images[n_train + n_val:]
        }

        for split_name, img_list in splits.items():
            out_dir = DEST_DIR / split_name / cls
            for img in tqdm(img_list, desc=f"{cls} → {split_name}", ncols=80):
                copy_or_convert(img, out_dir / img.name)

        print(f"{cls}: train={n_train}, val={n_val}, test={n_test}, total={n}")

if __name__ == "__main__":
    print("Splitting CRC dataset into 80/10/10 (NORM vs TUM)...")
    split_and_copy()
    print(f"Split saved to: {DEST_DIR}")
