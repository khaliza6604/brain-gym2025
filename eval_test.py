# eval_test.py — evaluasi ulang model di test set (671 citra)

from pathlib import Path
from ultralytics import YOLO
import torch

# --- Path dasar proyek ---
PROJECT_DIR = Path(__file__).resolve().parent

# Ganti nama run di sini kalau beda
CKPT = PROJECT_DIR / "runs" / "pose" / "finetune_20251017_092412" / "weights" / "best.pt"
DATA_YAML = PROJECT_DIR / "yolo11_pose_data" / "data.yaml"

if not CKPT.is_file():
    raise SystemExit(f"Checkpoint tidak ditemukan: {CKPT}")

print(f"[CKPT]  {CKPT}")
print(f"[DATA]  {DATA_YAML}")

# --- Pilih device (GPU kalau ada, kalau tidak pakai CPU) ---
device = "0" if torch.cuda.is_available() else "cpu"
print(f"[DEVICE] cuda_available={torch.cuda.is_available()} -> '{device}'")

# --- Load model ---
model = YOLO(str(CKPT))

# --- Evaluasi di TEST set (bukan train/val) ---
metrics = model.val(
    data=str(DATA_YAML),
    split="test",   # <- penting: pakai folder images/labels/test
    imgsz=960,      # samakan dengan training
    device=device,
    workers=0,      # aman untuk Windows
)

print("\n=== METRIK GLOBAL (TEST SET) ===")
for k, v in metrics.results_dict.items():
    try:
        print(f"{k:20s}: {float(v):.4f}")
    except Exception:
        print(f"{k:20s}: {v}")

# --- Tabel per kelas (Precision, Recall, mAP) ---
try:
    names = model.names
    if isinstance(names, dict):
        idx_name = [(i, names[i]) for i in sorted(names.keys())]
    else:
        idx_name = list(enumerate(names))

    print("\n=== PER KELAS (TEST SET) ===")
    print(f"{'id':>2}  {'kelas':<15}  {'P':>7}  {'R':>7}  {'mAP50':>8}  {'mAP50-95':>9}")
    for i, name in idx_name:
        p, r, ap50, ap5095 = metrics.class_result(i)
        print(f"{i:2d}  {name:<15}  {p:7.3f}  {r:7.3f}  {ap50:8.3f}  {ap5095:9.3f}")
except Exception as e:
    print("\n(Tabel per-kelas tidak tersedia:", e, ")")
