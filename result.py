# result.py
import pandas as pd, glob, os

# cari otomatis folder run terbaru
runs = sorted(glob.glob(r"runs/pose/*/results.csv"), key=os.path.getmtime)
if not runs: raise SystemExit("results.csv tidak ditemukan di runs/pose/*")
csv_path = runs[-1]
print("Memakai:", csv_path)

df = pd.read_csv(csv_path)

# contoh ringkas: ambil kolom utama (ubah sesuai kebutuhan)
cols = [c for c in df.columns if any(k in c for k in
        ["epoch","metrics/precision(B)","metrics/recall(B)","metrics/mAP50(B)","metrics/mAP50-95(B)"])]
print(df[cols].tail(10))  # 10 epoch terakhir
