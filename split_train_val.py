# split_train_val.py
import os, random, shutil, glob
from pathlib import Path

base = Path("yolo11_pose_data")
img_tr = base / "images/train"
lbl_tr = base / "labels/train"
img_va = base / "images/val"
lbl_va = base / "labels/val"
img_te = base / "images/test"   # kalau mau pakai nanti
lbl_te = base / "labels/test"

for p in [img_va, lbl_va, img_te, lbl_te]:
    p.mkdir(parents=True, exist_ok=True)

pairs = []
for ip in glob.glob(str(img_tr / "*.jpg")):
    stem = os.path.splitext(os.path.basename(ip))[0]
    lp = str(lbl_tr / f"{stem}.txt")
    pairs.append((ip, lp if os.path.exists(lp) else None))

random.seed(42)
random.shuffle(pairs)

n = len(pairs)
n_val = max(1, int(0.2 * n))   # 20% ke val
val_pairs = pairs[:n_val]

def mv(ip, lp, dst_img: Path, dst_lbl: Path):
    dst_img_path = dst_img / os.path.basename(ip)
    shutil.move(ip, dst_img_path)
    lbl_name = os.path.splitext(os.path.basename(ip))[0] + ".txt"
    dst_lbl_path = dst_lbl / lbl_name
    if lp and os.path.exists(lp):
        shutil.move(lp, dst_lbl_path)
    else:
        # buat label kosong (negative sample)
        open(dst_lbl_path, "w").close()

for ip, lp in val_pairs:
    mv(ip, lp, img_va, lbl_va)

print(f"Total: {n}, val: {len(val_pairs)}, train now: {len(glob.glob(str(img_tr/'*.jpg')))}")
