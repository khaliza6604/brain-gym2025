# split_to_val.py  (VERSI FIX)
import random, shutil
from pathlib import Path

ROOT = Path("yolo11_pose_data")
IMG_TR = ROOT / "images" / "train"
LBL_TR = ROOT / "labels" / "train"
IMG_VA = ROOT / "images" / "val"
LBL_VA = ROOT / "labels" / "val"

IMG_VA.mkdir(parents=True, exist_ok=True)
LBL_VA.mkdir(parents=True, exist_ok=True)

# Kumpulkan semua JPG di train (pakai Path, bukan glob string)
imgs = sorted(IMG_TR.glob("*.jpg"))
n = len(imgs)
if n == 0:
    raise SystemExit("Tidak ada gambar di images/train. Pastikan capture sudah tersimpan di sana.")

# Ambil 15% secara acak
random.seed(42)
take = max(1, int(0.15 * n))
pick = set(random.sample(imgs, take))

moved = 0
skipped_missing_lbl = 0

for ip in imgs:
    stem = ip.stem
    lp = LBL_TR / f"{stem}.txt"
    if ip in pick:
        if not lp.exists():
            # kalau label hilang, lewati agar set val tetap konsisten
            skipped_missing_lbl += 1
            continue
        # tujuan (semua Path → str saat move)
        dst_img = IMG_VA / f"{stem}.jpg"
        dst_lbl = LBL_VA / f"{stem}.txt"
        shutil.move(str(ip), str(dst_img))
        shutil.move(str(lp), str(dst_lbl))
        moved += 1

print(f"Moved to val: {moved} pairs (img+label). Missing label skipped: {skipped_missing_lbl}")
