# -*- coding: utf-8 -*-
"""
Binary Image Classification (with-person vs. without-person)
Using OpenCV (cv2.imread) + HOG features + LinearSVC (scikit-learn)

- Read images with cv2.imread in parallel (ThreadPoolExecutor) → Fast
- Stratified train/val/test split
- Train a linear SVM (class_weight = 'balanced') to prevent unbalanced data
- Test results: acc/precision/recall/f1/ROC-AUC + confusion matrix
- Save the model with joblib + mapping class
- NEW: Post-training export images into 3 folders:
    1) object_only/               -> no person (สิ่งของอย่างเดียว)
    2) person_front_object/       -> person + frontal face (หันหน้าเข้ากล้อง) + object
    3) person_object/             -> person + object (non-frontal or no frontal detected)

Requirements: opencv-python, scikit-learn, joblib, numpy, matplotlib
pip install opencv-python scikit-learn joblib matplotlib numpy
"""
import os, json, warnings, shutil, csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, accuracy_score,
                             precision_recall_fscore_support)
from joblib import dump
import matplotlib.pyplot as plt

# ---------------- CONFIG ----------------
DATA_DIR = '/Users/supakornsuksawat/Documents/model_fasion_test'    # <- โฟลเดอร์หลักที่มี 2 โฟลเดอร์ย่อยเป็นชื่อคลาส
IMG_SIZE = 128
TEST_RATIO = 0.15
VAL_RATIO = 0.15
N_WORKERS = max(2, os.cpu_count() or 4)
RANDOM_STATE = 42
OUTPUT_DIR = "/Users/supakornsuksawat/Documents/fasion_result_02"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# โฟลเดอร์ผลลัพธ์แบบ 3 หมวดใหม่
EXPORT_DIRS = {
    "object_only": os.path.join(OUTPUT_DIR, "object_only"),
    "person_front_object": os.path.join(OUTPUT_DIR, "person_front_object"),
    "person_object": os.path.join(OUTPUT_DIR, "person_object"),
}
for d in EXPORT_DIRS.values():
    os.makedirs(d, exist_ok=True)

# ----------------------------------------

# ปิดข้อความเตือนบางอย่าง
warnings.filterwarnings("once")

winSize = (IMG_SIZE, IMG_SIZE)
blockSize = (32, 32)
blockStride = (16, 16)
cellSize = (16, 16)
nbins = 9
hog = cv2.HOGDescriptor(winSize, blockSize, blockStride, cellSize, nbins)

# โหลด Haar cascade สำหรับตรวจหน้าตรง (frontal)
_frontal_xml = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
_face_cascade = cv2.CascadeClassifier(_frontal_xml)

def list_images(root: str):
    classes = sorted([d.name for d in Path(root).iterdir() if d.is_dir()])
    if len(classes) != 2:
        raise ValueError(f"Only 2 subclass folders are required, but found: {classes}")
    paths, labels = [], []
    exts = (".jpg",".jpeg",".png",".bmp",".tif",".tiff",".webp")
    for ci, cls in enumerate(classes):
        for p in Path(root, cls).rglob("*"):
            if p.suffix.lower() in exts:
                paths.append(str(p)); labels.append(ci)
    if not paths:
        raise ValueError("No images found in the specified folder.")
    return np.array(paths), np.array(labels, dtype=np.int32), classes

def compute_hog_feature(img_path: str) -> np.ndarray | None:
    """อ่านภาพด้วย cv2.imread + แปลงเป็น HOG vector"""
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, winSize, interpolation=cv2.INTER_AREA)
    feat = hog.compute(img)  # shape (N,1)
    return feat.reshape(-1)

def build_dataset(paths: np.ndarray, labels: np.ndarray, desc: str):
    """อ่านและแปลง features แบบขนาน"""
    feats, ys = [], []
    skipped = 0
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futures = {ex.submit(compute_hog_feature, p): (i, p) for i, p in enumerate(paths)}
        for fut in as_completed(futures):
            idx, p = futures[fut]
            f = fut.result()
            if f is None:
                skipped += 1
                continue
            feats.append(f)
            ys.append(labels[idx])
    X = np.vstack(feats).astype(np.float32)
    y = np.array(ys, dtype=np.int32)
    if skipped:
        print(f"[{desc}] Skip unreadable files : {skipped} pic")
    print(f"[{desc}] The picture is usable.: {len(y):,} | feature dim: {X.shape[1]}")
    return X, y

def has_frontal_face(gray_img: np.ndarray, min_rel_size: float = 0.12) -> bool:
    """
    ตรวจว่ามี 'หน้าตรง' หรือไม่ด้วย Haar cascade
    - min_rel_size: สัดส่วนความสูงของหน้าเทียบกับภาพ (กัน false positive เล็กมาก)
    """
    if gray_img is None or gray_img.size == 0:
        return False
    h, w = gray_img.shape[:2]
    faces = _face_cascade.detectMultiScale(
        gray_img,
        scaleFactor=1.1,
        minNeighbors=5,
        flags=cv2.CASCADE_SCALE_IMAGE,
        minSize=(int(w*min_rel_size), int(h*min_rel_size))
    )
    return len(faces) > 0

def decide_export_bucket(img_path: str, svm_pred_label: int, person_label_idx: int) -> str:
    """
    กำหนดโฟลเดอร์ปลายทางตามกติกา 3 หมวด
    - ถ้า SVM ทำนายว่า "ไม่มีคน" -> object_only
    - ถ้า SVM ทำนายว่า "มีคน" -> ตรวจหน้าตรง
        - ถ้าพบหน้าตรง -> person_front_object
        - ไม่พบ -> person_object
    """
    if svm_pred_label != person_label_idx:
        return "object_only"

    # อ่านภาพเทากำหนด threshold หน้าตรง
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        # ถ้าอ่านไม่ได้ จัดเป็น person_object ไว้ก่อน (อนุรักษ์นิยม)
        return "person_object"

    # ใช้รูปขนาดเดิม (ไม่ต้อง resize) เพื่อตรวจหน้า
    if has_frontal_face(img, min_rel_size=0.08):
        return "person_front_object"
    else:
        return "person_object"

# ---------- 1) เตรียมรายการไฟล์ ----------
paths, labels, classes = list_images(DATA_DIR)
print("Classes:", classes, "| Total number of images:", len(paths))

name_lower = [c.lower() for c in classes]
if any("with" in c or "person" in c for c in name_lower):
    # เดาแบบชาญฉลาดนิดหน่อย
    person_label_idx = 0
    best_score, best_idx = -1, 0
    for i, nm in enumerate(name_lower):
        score = 0
        if "with" in nm: score += 1
        if "person" in nm: score += 2
        if score > best_score:
            best_score, best_idx = score, i
    person_label_idx = best_idx
else:
    person_label_idx = 1

print(f"[INFO] Treat label index={person_label_idx} as 'with-person' class.")

# ---------- 2) แยก train/val/test (stratified) ----------
paths_tr, paths_te, y_tr, y_te = train_test_split(
    paths, labels, test_size=TEST_RATIO, stratify=labels, random_state=RANDOM_STATE
)
val_ratio_adj = VAL_RATIO / (1.0 - TEST_RATIO)
paths_tr, paths_va, y_tr, y_va = train_test_split(
    paths_tr, y_tr, test_size=val_ratio_adj, stratify=y_tr, random_state=RANDOM_STATE
)
print(f"Split => Train: {len(paths_tr):,}, Val: {len(paths_va):,}, Test: {len(paths_te):,}")

# ---------- 3) สร้าง X,y ด้วย cv2.imread + HOG ----------
X_tr, y_tr = build_dataset(paths_tr, y_tr, "TRAIN")
X_va, y_va = build_dataset(paths_va, y_va, "VAL")
X_te, y_te = build_dataset(paths_te, y_te, "TEST")

# ---------- 4) เทรนโมเดล (Pipeline: StandardScaler -> LinearSVC) ----------
clf = Pipeline([
    ("scaler", StandardScaler(with_mean=True)),
    ("svm", LinearSVC(C=1.0, class_weight="balanced", max_iter=10000, dual=True, tol=1e-4)),
])
clf.fit(X_tr, y_tr)

# ---------- 5) ประเมินบน VAL ----------
val_scores = clf.decision_function(X_va)
val_pred   = clf.predict(X_va)
print("\n[VAL] report")
print(classification_report(y_va, val_pred, target_names=classes, digits=4))
try:
    val_auc = roc_auc_score(y_va, val_scores)
    print(f"[VAL] ROC-AUC: {val_auc:.4f}")
except Exception:
    pass

# ---------- 6) ประเมินบน TEST ----------
test_scores = clf.decision_function(X_te)
y_hat = clf.predict(X_te)

print("\n[TEST] report")
print(classification_report(y_te, y_hat, target_names=classes, digits=4))
acc = accuracy_score(y_te, y_hat)
prec, rec, f1, _ = precision_recall_fscore_support(y_te, y_hat, average="binary", pos_label=person_label_idx)
print(f"[TEST] ACC={acc:.4f}  P={prec:.4f}  R={rec:.4f}  F1={f1:.4f}")
try:
    auc = roc_auc_score((y_te == person_label_idx).astype(int), test_scores if test_scores.ndim==1 else test_scores[:,person_label_idx])
    print(f"[TEST] ROC-AUC={auc:.4f}")
except Exception:
    pass

# Confusion Matrix
cm = confusion_matrix(y_te, y_hat)
plt.figure(figsize=(4,4))
plt.imshow(cm, interpolation='nearest')
plt.title("Confusion Matrix")
plt.colorbar()
tick = np.arange(len(classes))
plt.xticks(tick, classes, rotation=45, ha="right")
plt.yticks(tick, classes)
thresh = cm.max()/2 if cm.size else 0
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, str(cm[i,j]),
                 ha="center", va="center",
                 color="white" if cm[i,j] > thresh else "black")
plt.ylabel("True")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150)

# ---------- 7) บันทึกโมเดล + mapping ----------
dump(clf, os.path.join(OUTPUT_DIR, "hog_svm.joblib"))
with open(os.path.join(OUTPUT_DIR, "classes.json"), "w", encoding="utf-8") as f:
    json.dump({"classes": classes, "with_person_label_index": person_label_idx}, f, ensure_ascii=False, indent=2)

print("\nsave model :", os.path.join(OUTPUT_DIR, "hog_svm.joblib"))


print("\n[EXPORT] Classifying and exporting images into 3 folders...")


all_paths = paths
def _feat_or_none(p):
    try:
        return compute_hog_feature(p)
    except Exception:
        return None

features, valid_idx = [], []
with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
    futures = {ex.submit(_feat_or_none, p): i for i, p in enumerate(all_paths)}
    for fut in as_completed(futures):
        i = futures[fut]
        feat = fut.result()
        if feat is not None:
            features.append(feat)
            valid_idx.append(i)

if not features:
    raise RuntimeError("No features extracted for export stage.")

X_all = np.vstack(features).astype(np.float32)
pred_all = clf.predict(X_all)

# สร้างไฟล์ manifest ไว้ตรวจสอบ
manifest_path = os.path.join(OUTPUT_DIR, "classification_manifest.csv")
with open(manifest_path, "w", newline="", encoding="utf-8") as mf:
    writer = csv.writer(mf)
    writer.writerow(["src_path", "predicted_binary_label", "export_bucket", "export_path"])

    for feat_idx, img_idx in enumerate(valid_idx):
        img_path = all_paths[img_idx]
        pred_label = int(pred_all[feat_idx])

        bucket_key = decide_export_bucket(img_path, pred_label, person_label_idx)
        dst_dir = EXPORT_DIRS[bucket_key]
        dst_path = os.path.join(dst_dir, os.path.basename(img_path))

        # กันชื่อชนกัน: ถ้าซ้ำ ให้เติมเลขนับ
        base = Path(dst_path).stem
        ext = Path(dst_path).suffix
        k = 1
        while os.path.exists(dst_path):
            dst_path = os.path.join(dst_dir, f"{base}_{k}{ext}")
            k += 1

        try:
            shutil.copy2(img_path, dst_path)
        except Exception as e:
            print(f"[WARN] copy failed: {img_path} -> {dst_path} ({e})")
            continue

        writer.writerow([img_path, pred_label, bucket_key, dst_path])

print(f"[EXPORT] Done. Manifest saved to: {manifest_path}")
print("Output folders:")
for k, v in EXPORT_DIRS.items():
    print(f"  - {k}: {v}")

print("\nDone ✅")
