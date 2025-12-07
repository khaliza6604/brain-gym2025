# resume_safe.py — lanjut training dari checkpoint terbaru, aman di Windows
import os, glob, time
from pathlib import Path
from ultralytics import YOLO
import torch
import pandas as pd
import multiprocessing as mp

PROJECT_DIR = Path.cwd()
DATA_YAML = str(PROJECT_DIR / "yolo11_pose_data" / "data.yaml")

def main():
    assert os.path.exists(DATA_YAML), f"data.yaml tidak ditemukan: {DATA_YAML}"

    # --- cari checkpoint terbaru ---
    cands = glob.glob("runs/pose/*/weights/last.pt") or []
    cands += glob.glob("runs/pose/*/weights/best.pt") or []
    if not cands:
        raise SystemExit("Tidak ditemukan last.pt/best.pt di runs/pose/*/weights/")
    ckpt = max(cands, key=os.path.getmtime)
    run_dir = Path(ckpt).parents[1]  # .../runs/pose/<exp>/
    print(f"[CKPT] {ckpt}")
    print(f"[RUN ] {run_dir}")

    # --- device & setingan ringan ---
    HAS_CUDA = torch.cuda.is_available()
    DEVICE   = '0' if HAS_CUDA else 'cpu'
    AMP      = bool(HAS_CUDA)
    print(f"[DEV ] cuda_available={HAS_CUDA} -> device={DEVICE}, amp={AMP}")

    # --- info epoch terakhir (jika ada) ---
    csv = run_dir / "results.csv"
    if csv.exists():
        try:
            df = pd.read_csv(csv)
            if "epoch" in df.columns and len(df):
                print(f"[INFO] last epoch: {int(df['epoch'].iloc[-1])}")
        except Exception as e:
            print(f"[WARN] gagal baca {csv}: {e}")

    # --- model & argumen paksa (workers=0) ---
    model = YOLO(ckpt)
    model.overrides = {**getattr(model, "overrides", {}), "workers": 0}

    try:
        results = model.train(
            data=DATA_YAML,
            resume=True,          # lanjut run yang sama
            device=DEVICE,
            workers=0,            # penting di Windows
            cache=False,
            rect=True,
            mosaic=0.0,           # cegah transisi mosaic
            save_period=10,
            patience=30,
            amp=AMP,
        )
    except AssertionError as e:
        if "nothing to resume" in str(e).lower():
            print("[WARN] nothing to resume -> mulai finetune baru dari ckpt")
            ts = time.strftime("%Y%m%d_%H%M%S")
            model.overrides = {**getattr(model, "overrides", {}),
                                "project":"runs/pose", "name":f"finetune_{ts}", "exist_ok":True,
                                "workers": 0}
            results = model.train(
                data=DATA_YAML,
                resume=False,
                epochs=50,
                device=DEVICE,
                workers=0,
                cache=False,
                rect=True,
                mosaic=0.0,
                save_period=10,
                patience=30,
                amp=AMP,
            )
        else:
            raise
    print("[DONE] resume/finetune selesai.")

if __name__ == "__main__":
    # guard WAJIB di Windows untuk multiprocessing
    mp.freeze_support()
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    # juga matikan workers via env sebagai jaring pengaman
    os.environ["YOLO_WORKERS"] = "0"
    main()
