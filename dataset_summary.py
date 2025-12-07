import os, glob, collections, yaml
from pathlib import Path

ROOT = Path("yolo11_pose_data")
DATA_YAML = ROOT / "data.yaml"

# Load nama kelas dari data.yaml
with open(DATA_YAML, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

names = cfg.get("names", {})
if isinstance(names, dict):
    id2name = {int(k): v for k, v in names.items()}
elif isinstance(names, list):
    id2name = {i: n for i, n in enumerate(names)}
else:
    id2name = {}

SPLITS = ["train", "val", "test"]

# Inisialisasi counter
total_labels = 0
total_labels_no_test = 0
total_train = 0
total_val = 0

kept_labels = 0
kept_labels_no_test = 0
kept_train = 0
kept_val = 0

perclass_total = collections.Counter()
perclass_kept = collections.Counter()

# Loop per split
for split in SPLITS:
    lbl_dir = ROOT / "labels" / split
    lbl_files = sorted(glob.glob(str(lbl_dir / "*.txt")))

    if split != "test":
        total_labels_no_test += len(lbl_files)

    if split == "train":
        total_train += len(lbl_files)
    elif split == "val":
        total_val += len(lbl_files)

    total_labels += len(lbl_files)

    for lp in lbl_files:
        lines = [ln.strip() for ln in open(lp, "r", encoding="utf-8").read().splitlines() if ln.strip() != ""]
        if lines:
            for ln in lines:
                cls_id = int(ln.split()[0])
                cls_name = id2name.get(cls_id, str(cls_id))
                perclass_total[cls_name] += 1
                perclass_kept[cls_name] += 1
            kept_labels += 1
            if split != "test":
                kept_labels_no_test += 1
            if split == "train":
                kept_train += 1
            elif split == "val":
                kept_val += 1
        else:
            perclass_total["empty"] += 1

# Cetak hasil
print("=== TOTAL KESELURUHAN (DATA KOTOR/NETTO) ===")
print("Total file labels          :", total_labels)
print("Total file labels (tanpa test) :", total_labels_no_test)
print("Total labels train         :", total_train)
print("Total labels val           :", total_val)
print("Total per kelas (gabungan, termasuk empty):")
for k, v in perclass_total.items():
    print(f"  {k}: {v}")

print("\n=== TOTAL DATA BERSIH (KEPT) ===")
print("Total kept (semua split)  :", kept_labels)
print("Total kept (tanpa test)   :", kept_labels_no_test)
print("Total kept train           :", kept_train)
print("Total kept val             :", kept_val)
print("Total per kelas kept (gabungan, termasuk empty):")
for k, v in perclass_kept.items():
    print(f"  {k}: {v}")
