import os, glob, yaml, collections, pathlib, csv

ROOT = pathlib.Path.cwd() / "yolo11_pose_data"
DATA_YAML = ROOT / "data.yaml"
assert DATA_YAML.exists(), f"data.yaml tidak ditemukan di {DATA_YAML}"

with open(DATA_YAML, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

names = cfg.get("names", {})
if isinstance(names, dict):
    id2name = {int(k): v for k, v in names.items()}
elif isinstance(names, list):
    id2name = {i: n for i, n in enumerate(names)}
else:
    id2name = {}

splits = ["train", "val", "test"]
summary_rows = []
perclass_global = collections.Counter()

for sp in splits:
    img_dir = ROOT / "images" / sp
    lbl_dir = ROOT / "labels" / sp
    imgs = sorted(glob.glob(str(img_dir / "*.jpg"))) + sorted(glob.glob(str(img_dir / "*.png")))
    lbls = sorted(glob.glob(str(lbl_dir / "*.txt"))) if lbl_dir.exists() else []
    n_img = len(imgs)
    n_lbl = len(lbls)

    # hitung distribusi kelas (berdasar baris label = 1 instance)
    perclass = collections.Counter()
    n_empty = 0
    for lp in lbls:
        lines = [ln.strip() for ln in open(lp, "r", encoding="utf-8", errors="ignore").read().splitlines() if ln.strip() != ""]
        if not lines:
            n_empty += 1
            continue
        for ln in lines:
            try:
                cid = int(float(ln.split()[0]))
                perclass[cid] += 1
                perclass_global[cid] += 1
            except Exception:
                pass

    # ringkas per split
    row = {
        "split": sp,
        "images": n_img,
        "labels_files": n_lbl,
        "empty_labels": n_empty,
    }
    for k, v in perclass.items():
        row[f"class_{id2name.get(k, k)}"] = v
    summary_rows.append(row)

# tampilkan ringkas di terminal
print("=== RINGKASAN PER SPLIT ===")
for row in summary_rows:
    print(row)

print("\n=== DISTRIBUSI KELAS GLOBAL ===")
for cid, count in sorted(perclass_global.items()):
    print(f"{cid} ({id2name.get(cid, cid)}): {count}")

# simpan CSV
out_csv = pathlib.Path("dataset_report.csv")
all_keys = {"split", "images", "labels_files", "empty_labels"}
for row in summary_rows:
    all_keys |= set(row.keys())
all_keys = list(all_keys)

with open(out_csv, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=all_keys)
    w.writeheader()
    for row in summary_rows:
        w.writerow(row)

print(f"\nReport tersimpan: {out_csv.resolve()}")
