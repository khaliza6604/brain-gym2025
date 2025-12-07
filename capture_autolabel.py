import cv2, time, os, json, glob, math
import numpy as np
from pathlib import Path

# ================== KONFIGURASI DASAR ==================
# Folder output (ikut struktur dataset kamu)
OUT_DIR = Path("yolo11_pose_data")
IMG_DIR = OUT_DIR / "images" / "train"
LBL_DIR = OUT_DIR / "labels" / "train"
for p in [IMG_DIR, LBL_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# Sumber kelas: prioritas metadata_pose.json, fallback ke data.yaml / model.names
META_CANDIDATES = sorted(glob.glob("export_android_*/onnx_bundle/metadata_pose.json")) \
                or ["yolo11_pose_data/data.yaml"]  # fallback

# Ambil daftar nama kelas (list)
def load_names():
    # coba metadata_pose.json
    for mp in META_CANDIDATES:
        if mp.endswith(".json") and os.path.exists(mp):
            try:
                with open(mp, "r") as f:
                    meta = json.load(f)
                if isinstance(meta.get("names"), list):
                    return meta["names"]
            except Exception:
                pass
        elif mp.endswith(".yaml") and os.path.exists(mp):
            # naive yaml reader (tanpa dependensi pyyaml)
            txt = open(mp, "r", encoding="utf-8").read()
            if "names:" in txt:
                # dukung format dict {0: name} atau list [name, ...]
                # sederhana: cari baris "names:" lalu kumpulkan baris indent berikutnya
                lines = txt.splitlines()
                start = next((i for i,l in enumerate(lines) if l.strip().startswith("names:")), None)
                if start is not None:
                    block = []
                    for j in range(start+1, len(lines)):
                        if not lines[j].startswith(" "):
                            break
                        block.append(lines[j].strip())
                    if block and block[0].startswith("["):
                        # list
                        try:
                            arr = eval("".join(block))
                            if isinstance(arr, list):
                                return arr
                        except Exception:
                            pass
                    else:
                        # dict 0: kelas
                        names = {}
                        for b in block:
                            # contoh: "0: hand"
                            if ":" in b:
                                k, v = b.split(":", 1)
                                try:
                                    idx = int(k)
                                    names[idx] = v.strip().strip("'\"")
                                except Exception:
                                    pass
                        if names:
                            return [names[i] for i in sorted(names.keys())]
    raise RuntimeError("Tidak bisa memuat daftar kelas dari metadata_pose.json atau data.yaml")

NAMES = load_names()
print("Kelas (urutan model):", NAMES)

# Abaikan kelas "objects" saat capture
IGNORE_CLASSES = {"objects"}
USE_CLASSES = [n for n in NAMES if n not in IGNORE_CLASSES]
if not USE_CLASSES:
    raise RuntimeError("Semua kelas terabaikan. Periksa IGNORE_CLASSES.")

# Map angka keyboard -> index kelas
# 1..9 untuk kelas pertama s.d ke-9, dst (otomatis sepanjang USE_CLASSES)
KEY_MAP = {}
for i, name in enumerate(USE_CLASSES, start=1):
    KEY_MAP[ord(str((i-1)%9 + 1))] = i-1  # tekan 1..9 cycle per 9 kelas

# Capture rate saat rekam kontinu
TARGET_FPS = 4.0            # ~4 fps
MIN_INTERVAL = 1.0 / TARGET_FPS

# Ukuran minimal bbox relatif agar disimpan (supaya tidak nyasar tangan super kecil)
MIN_AREA_REL = 0.008        # 0.8% dari frame

# ================== MEDIAPIPE HANDS ==================
import mediapipe as mp
mp_hands = mp.solutions.hands.Hands(
    static_image_mode=False,    # stream
    max_num_hands=2,
    min_detection_confidence=0.35,  # agak longgar supaya lebih recall
    min_tracking_confidence=0.35
)

# ================== UTIL: Ekstrak kpts & bbox ==================
V_VISIBLE = 2  # nilai visibility untuk format YOLO (x, y, v)
def mediapipe_kpts_norm(img_bgr):
    """Return list of ((cx,cy,bw,bh), kpts_flat_norm) untuk tiap tangan.
        Semua koordinat ter-normalisasi [0..1].
    """
    h, w = img_bgr.shape[:2]
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    res = mp_hands.process(rgb)
    out = []
    if not res.multi_hand_landmarks:
        return out
    for hand in res.multi_hand_landmarks:
        xs, ys, kv = [], [], []
        for lm in hand.landmark:
            x = float(np.clip(lm.x, 0, 1))
            y = float(np.clip(lm.y, 0, 1))
            xs.append(x); ys.append(y); kv.extend([x, y, V_VISIBLE])
        x0, x1 = max(0.0, min(xs)), min(1.0, max(xs))
        y0, y1 = max(0.0, min(ys)), min(1.0, max(ys))
        pad = 0.05
        x0, x1 = max(0.0, x0 - pad), min(1.0, x1 + pad)
        y0, y1 = max(0.0, y0 - pad), min(1.0, y1 + pad)
        bw, bh = max(1e-6, x1-x0), max(1e-6, y1-y0)
        # filter area kecil agar tak nyasar
        if bw * bh < MIN_AREA_REL:
            continue
        cx, cy = x0 + bw/2, y0 + bh/2
        out.append(((cx,cy,bw,bh), kv))
    return out

# ================== MAIN LOOP ==================
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

current_cls_idx = 0  # index dalam USE_CLASSES
recording = False
last_save_t = 0.0
counter = 0

help_lines = [
    "Controls:",
    "  [1..9]  : pilih kelas",
    "  R       : start/stop rekam kontinu",
    "  C       : capture 1 frame (single shot)",
    "  N       : simpan NEGATIVE sample (tanpa label)",
    "  Q/ESC   : keluar",
    "",
    f"Kelas aktif sekarang: {USE_CLASSES[current_cls_idx]}",
]

def draw_help(img):
    y = 20
    for i, t in enumerate(help_lines):
        col = (0,255,0) if "Kelas aktif" in t else (255,255,255)
        cv2.putText(img, t, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 3, cv2.LINE_AA)
        cv2.putText(img, t, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col,       1, cv2.LINE_AA)
        y += 22

def save_sample(frame_bgr, label_lines):
    global counter
    stem = f"cap_{int(time.time())}_{counter:06d}"
    img_path = IMG_DIR / f"{stem}.jpg"
    lbl_path = LBL_DIR / f"{stem}.txt"
    cv2.imwrite(str(img_path), frame_bgr)
    with open(lbl_path, "w") as f:
        f.writelines([ln + "\n" for ln in label_lines])
    counter += 1
    return img_path, lbl_path

print("Siap. Tekan 1..9 untuk memilih kelas, R untuk rekam, C single-shot, N negative, Q keluar.")

while True:
    ok, frame = cap.read()
    if not ok:
        print("Webcam tidak terbaca."); break

    # overlay UI
    disp = frame.copy()
    draw_help(disp)

    # tulis status rekam
    status = f"Recording: {'ON' if recording else 'OFF'} | Class: {USE_CLASSES[current_cls_idx]}"
    cv2.putText(disp, status, (12, disp.shape[0]-14), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0,0,0), 3, cv2.LINE_AA)
    cv2.putText(disp, status, (12, disp.shape[0]-14), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0,255,255) if recording else (255,255,255), 1, cv2.LINE_AA)

    cv2.imshow("Auto-Capture + Auto-Label (MediaPipe Hands)", disp)
    key = cv2.waitKey(1) & 0xFF

    # Ganti kelas jika tekan 1..9
    if key in KEY_MAP:
        current_cls_idx = KEY_MAP[key] % len(USE_CLASSES)
        help_lines[-1] = f"Kelas aktif sekarang: {USE_CLASSES[current_cls_idx]}"

    # Toggle rekam
    if key in (ord('r'), ord('R')):
        recording = not recording
        last_save_t = 0.0  # reset agar segera ambil

    # Single-shot (C)
    if key in (ord('c'), ord('C')):
        # deteksi, tulis label
        dets = mediapipe_kpts_norm(frame)
        lines = []
        if dets:
            cls_name = USE_CLASSES[current_cls_idx]
            # index kelas global harus sesuai urutan NAMES asli
            global_cls_id = NAMES.index(cls_name)
            for (cx,cy,bw,bh), kv in dets:
                row = [global_cls_id, cx, cy, bw, bh] + kv
                lines.append(" ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in row))
        else:
            # tidak ada tangan → boleh dianggap "negative"? untuk single-shot, kita simpan label kosong
            lines = []
        ip, lp = save_sample(frame, lines)
        print(f"[Single] saved: {ip.name}, labels: {len(lines)}")

    # Negative (N): simpan gambar dengan label kosong
    if key in (ord('n'), ord('N')):
        ip, lp = save_sample(frame, [])
        print(f"[Negative] saved: {ip.name} (no labels)")

    # Rekam kontinu
    if recording:
        t = time.time()
        if (t - last_save_t) >= MIN_INTERVAL:
            last_save_t = t
            dets = mediapipe_kpts_norm(frame)
            lines = []
            if dets:
                cls_name = USE_CLASSES[current_cls_idx]
                global_cls_id = NAMES.index(cls_name)
                for (cx,cy,bw,bh), kv in dets:
                    row = [global_cls_id, cx, cy, bw, bh] + kv
                    lines.append(" ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in row))
            else:
                # ketika rekam, kalau tidak ada tangan kita tetap simpan NEGATIVE sesekali
                # supaya model belajar "diam". Di sini: simpan kosong juga.
                lines = []
            ip, lp = save_sample(frame, lines)
            print(f"[Rec] saved: {ip.name}, labels: {len(lines)}")

    # Keluar
    if key in (ord('q'), ord('Q'), 27):
        break

cap.release()
cv2.destroyAllWindows()
print("Selesai.")