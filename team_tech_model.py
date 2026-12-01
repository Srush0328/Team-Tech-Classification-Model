import random
import shutil
from pathlib import Path

SRC = Path(r"C:\Users\srush\Downloads\coco_micromobility")
OUT = Path(r"C:\Users\srush\datasets\micromobility_split")
NAMES = {0: "person", 1: "bicycle", 2: "skateboard"}
RATIOS = (0.8, 0.1, 0.1)          # train / val / test
random.seed(0)

def stratum(label_file):
    """Group each image by its rarest class so rare classes land in every split."""
    ids = {int(line.split()[0]) for line in label_file.read_text().splitlines() if line.strip()}
    for c in (2, 1, 0):           # skateboard, then bicycle, then person
        if c in ids:
            return c
    return 0

groups = {0: [], 1: [], 2: []}
for lf in sorted((SRC / "labels" / "val").glob("*.txt")):
    if (SRC / "images" / "val" / f"{lf.stem}.jpg").exists():
        groups[stratum(lf)].append(lf.stem)

splits = {"train": [], "val": [], "test": []}
for stems in groups.values():
    random.shuffle(stems)
    n = len(stems)
    a = int(n * RATIOS[0])
    b = a + int(n * RATIOS[1])
    splits["train"] += stems[:a]
    splits["val"] += stems[a:b]
    splits["test"] += stems[b:]

for split, stems in splits.items():
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    for s in stems:
        shutil.copy(SRC / "images" / "val" / f"{s}.jpg", OUT / "images" / split / f"{s}.jpg")
        shutil.copy(SRC / "labels" / "val" / f"{s}.txt", OUT / "labels" / split / f"{s}.txt")
    print(split, len(stems), "images")

names = "\n".join(f"  {i}: {n}" for i, n in NAMES.items())
(OUT / "data.yaml").write_text(
    f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n"
)
print("wrote", OUT / "data.yaml")