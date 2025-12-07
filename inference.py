from ultralytics import YOLO

# 1. Load model dari best.pt
model = YOLO("D:\SKRIPSI 2025\BRAINGYM\runs\pose\finetune_20251017_092412\weights\best.pt")  # sesuaikan path

# 2. Lihat info singkat model
model.info()  # summary arsitektur + parameter

# 3. Lihat daftar nama kelas
print(model.names)

# 4. Coba inferensi di satu gambar
results = model("sample_image.jpg", save=True, conf=0.5)

# 5. Print hasilnya
for r in results:
    print(r.boxes)      # bounding box
    print(r.keypoints)  # untuk YOLO-Pose
