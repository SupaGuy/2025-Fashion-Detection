# -*- coding: utf-8 -*-
import os, json, shutil, uuid, csv
from pathlib import Path

import cv2
import numpy as np
from joblib import load

# ---------- ต้องใช้ค่าขนาดภาพเดียวกับตอนเทรน ----------
IMG_SIZE = 128  # ให้ตรงกับตอนเทรน HOG+SVM

def _make_hog(img_size=128):
    winSize = (img_size, img_size)
    blockSize = (32, 32)
    blockStride = (16, 16)
    cellSize = (16, 16)
    nbins = 9
    return cv2.HOGDescriptor(winSize, blockSize, blockStride, cellSize, nbins)

def _compute_hog_feature(img_path: str, hog, img_size=128):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
    feat = hog.compute(img)
    return feat.reshape(-1).astype(np.float32)

def _iter_images(root: Path, exts=(".jpg",".jpeg",".png",".bmp",".tif",".tiff",".webp")):
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            yield p

def _unique_dest(dest_path: Path) -> Path:
    """กันชื่อชนกัน: ถ้ามีแล้ว เติม -<shortuuid> ก่อนนามสกุล"""
    if not dest_path.exists():
        return dest_path
    stem, suf = dest_path.stem, dest_path.suffix
    return dest_path.with_name(f"{stem}-{uuid.uuid4().hex[:6]}{suf}")

# ---------- Haar cascade สำหรับ 'หน้าตรง' ----------
_FACE_CASCADE = cv2.CascadeClassifier(
    os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
)

def _has_frontal_face(gray_img: np.ndarray, min_rel_size: float = 0.08) -> bool:
    """
    ตรวจว่ามี 'หน้าตรง' หรือไม่ด้วย Haar cascade
    - min_rel_size: สัดส่วนความสูงใบหน้าเทียบกับภาพ (กัน false positive เล็กมาก)
    """
    if gray_img is None or gray_img.size == 0:
        return False
    h, w = gray_img.shape[:2]
    faces = _FACE_CASCADE.detectMultiScale(
        gray_img,
        scaleFactor=1.1,
        minNeighbors=5,
        flags=cv2.CASCADE_SCALE_IMAGE,
        minSize=(int(w*min_rel_size), int(h*min_rel_size)),
    )
    return len(faces) > 0

def _decide_bucket(img_path: Path, predicted_label: int, person_label_idx: int) -> str:
    """
    กำหนดโฟลเดอร์ผลลัพธ์ 3 หมวด:
      - ถ้า predicted != person_label_idx -> 'object_only'
      - ถ้า predicted == person_label_idx -> ตรวจ 'หน้าตรง'
          - เจอหน้าตรง -> 'person_front_object'
          - ไม่เจอ -> 'person_object'
    """
    if predicted_label != person_label_idx:
        return "object_only"

    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        # อ่านไม่ได้ ให้ถือว่าเป็น person_object ไว้ก่อน
        return "person_object"

    return "person_front_object" if _has_frontal_face(gray, min_rel_size=0.08) else "person_object"

def _infer_with_person_index(classes: list[str]) -> int:
    """เดา index ของคลาส 'with-person' จากชื่อโฟลเดอร์ ถ้าเดาไม่ได้ให้คืน 1"""
    lows = [c.lower() for c in classes]
    best_idx, best_score = 1, -1
    for i, nm in enumerate(lows):
        score = 0
        if "with" in nm: score += 1
        if "person" in nm: score += 2
        if "human" in nm: score += 1
        if score > best_score:
            best_score, best_idx = score, i
    return best_idx if best_score >= 0 else 1

def sort_images_with_model_3buckets(
    input_dir: str,
    output_root: str,
    model_path: str,
    classes_json: str,
    action: str = "move",               # "move" หรือ "copy"
    unsure_margin: float | None = None  # ถ้า |score| < margin → ไป _unsure
):
    """
    ใช้โมเดล HOG+SVM (LinearSVC) แยกรูปจาก input_dir ไปเก็บที่ output_root ใน 3 โฟลเดอร์:
      - object_only/
      - person_front_object/
      - person_object/

    พารามิเตอร์:
    - action: "move" จะย้ายไฟล์, "copy" จะคัดลอก
    - unsure_margin: ตั้ง threshold สำหรับเคสไม่มั่นใจ (LinearSVC ใช้ decision_function)
                     ถ้า None จะไม่แยก _unsure
    """
    input_dir = Path(input_dir)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    # อ่านโมเดล + ชื่อคลาส และ with_person_label_index (ถ้ามี)
    model = load(model_path)
    with open(classes_json, "r", encoding="utf-8") as f:
        meta = json.load(f)
    classes = meta.get("classes", [])
    person_label_idx = meta.get("with_person_label_index", None)
    if person_label_idx is None:
        # Fallback: เดาจากชื่อคลาส
        person_label_idx = _infer_with_person_index(classes)

    # เตรียมโฟลเดอร์ผลลัพธ์ 3 หมวด + _unsure (ถ้าตั้ง margin)
    out_dirs = {
        "object_only": output_root / "object_only",
        "person_front_object": output_root / "person_front_object",
        "person_object": output_root / "person_object",
    }
    for d in out_dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    unsure_dir = None
    if unsure_margin is not None:
        unsure_dir = output_root / "_unsure"
        unsure_dir.mkdir(parents=True, exist_ok=True)

    # เตรียม HOG
    hog = _make_hog(IMG_SIZE)

    # สแกนไฟล์รูป
    img_paths = list(_iter_images(input_dir))
    if not img_paths:
        print("ไม่พบไฟล์รูปใน:", input_dir)
        return

    # แปลงเป็น HOG (batch)
    features, good_paths, bad_paths = [], [], []
    for p in img_paths:
        feat = _compute_hog_feature(str(p), hog, IMG_SIZE)
        if feat is None:
            bad_paths.append(p)
            continue
        features.append(feat)
        good_paths.append(p)

    if bad_paths:
        print(f"ข้ามไฟล์ที่อ่านไม่ได้: {len(bad_paths)}")
    if not good_paths:
        print("ไม่มีไฟล์ที่อ่านได้สำหรับทำนาย")
        return

    X = np.vstack(features)              # (N, D)
    scores = model.decision_function(X)  # (N,) สำหรับ LinearSVC binary
    preds  = (scores >= 0).astype(int)   # 0/1

    # สรุปผล + บันทึก manifest
    manifest = output_root / "classification_manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as mf:
        w = csv.writer(mf)
        w.writerow(["src_path", "dst_path", "bucket", "pred_label", "score", "action", "status"])

        moved = copied = unsure_cnt = skipped = 0

        for p, yhat, s in zip(good_paths, preds, scores):
            # ถ้าไม่มั่นใจ → _unsure
            if unsure_margin is not None and abs(float(s)) < float(unsure_margin):
                bucket = "_unsure"
                dst_dir = unsure_dir
                unsure_cnt += 1
            else:
                bucket = _decide_bucket(p, int(yhat), int(person_label_idx))
                dst_dir = out_dirs[bucket]

            dst_path = _unique_dest(dst_dir / p.name)
            try:
                if action == "copy":
                    shutil.copy2(str(p), str(dst_path))
                    copied += 1
                    status = "copied"
                else:
                    shutil.move(str(p), str(dst_path))
                    moved += 1
                    status = "moved"
                w.writerow([str(p), str(dst_path), bucket, int(yhat), float(s), action, status])
            except Exception as e:
                skipped += 1
                w.writerow([str(p), "", bucket, int(yhat), float(s), action, f"error:{e}"])

    # สรุปบนหน้าจอ
    print("\n=== SUMMARY ===")
    print(f"Total images (readable): {len(good_paths)}")
    print(f"Moved : {moved}")
    print(f"Copied: {copied}")
    if unsure_margin is not None:
        print(f"Unsure (< margin): {unsure_cnt}")
    print(f"Skipped (errors): {skipped}")
    print(f"Manifest saved at: {manifest}")

# ================== USAGE ==================
sort_images_with_model_3buckets(
    input_dir="/Users/supakornsuksawat/Desktop/test_fasion",         # โฟลเดอร์ที่มีรูปคละ
    output_root="/Users/supakornsuksawat/Desktop/model_fasion_sorted",# จะสร้างโฟลเดอร์ผลลัพธ์ไว้ที่นี่
    model_path="/Users/supakornsuksawat/Documents/fasion_result_02/hog_svm.joblib",   # จากสคริปต์เทรนด้านบน
    classes_json="/Users/supakornsuksawat/Documents/fasion_result_02/classes.json",   # มี with_person_label_index
    action="copy",                   # "move" หรือ "copy"
    unsure_margin=0.30               # Optional: ถ้า |score| < 0.3 → ไป _unsure
)
