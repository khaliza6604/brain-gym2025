import cv2, json, time
from ultralytics import YOLO

MODEL = r"runs/pose/finetune_20251017_092412/weights/best.pt"  # path
META  = r"metadata_pose.json"  

# --- nama kelas (fallback kalau metadata tak ada) ---
try:
    with open(META, "r") as f:
        names = json.load(f)["names"]
except Exception:
    names = ["objects","back-slap","default","little_finger","peace","pistol","thumb_side"]

model = YOLO(MODEL)

CONF = 0.35    
IOU  = 0.50

cap = cv2.VideoCapture(0)  
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)

print("Press Q/ESC to quit")
t0, n = time.time(), 0
while True:
    ok, frame = cap.read()
    if not ok: break
    res = model.predict(
        frame, imgsz=960, conf=CONF, iou=IOU,
        device='0',            # 'cpu' kalau tanpa CUDA
        verbose=False
    )[0]
    vis = res.plot()          # bbox + keypoints
    # opsional: tampilkan hanya kelas tertentu (mis. peace/back-slap)
    # idx_keep = [i for i,c in enumerate(res.boxes.cls.tolist()) if names[int(c)] in {"peace","back-slap"}]
    # vis = res.plot(idx=idx_keep)

    n += 1
    if n % 30 == 0:           # tampilkan FPS tiap 30 frame
        fps = n/(time.time()-t0)
        cv2.putText(vis, f"{fps:.1f} FPS", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1,(0,255,0),2)
    cv2.imshow("BrainGym Pose (Q/Esc to exit)", vis)
    k = cv2.waitKey(1) & 0xFF
    if k in (27, ord('q'), ord('Q')): break

cap.release()
cv2.destroyAllWindows()
