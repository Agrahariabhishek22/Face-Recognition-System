"""
codex resume 019cd13a-1238-7321-ace2-efe85d331c47
STEP 1 — Optimized Offline Face Alignment
==========================================
Optimizations:
1. RetinaFace model ek baar load, baar baar nahi
2. Images pehle 320px pe resize → RetinaFace fast
3. tqdm se progress track
4. Resume support — already done skip
5. Parallel ZIP read with ThreadPoolExecutor
"""

import os, sys, zipfile, subprocess, importlib.util
import numpy as np
import cv2
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

if importlib.util.find_spec("tf_keras") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "tf-keras"])
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

# ── Config ───────────────────────────────────────────────────────────────────
ZIP_PATH     = "/content/drive/MyDrive/subjects_0-1999_72_imgs.zip"
OUTPUT_DIR   = "/content/face_aligned_local"   # LOCAL pehle (fast!), baad me Drive copy
DRIVE_DIR    = "/content/drive/MyDrive/aligned_faces"
FAIL_LOG     = "/content/drive/MyDrive/alignment_failures.txt"
IMAGE_EXTS   = (".jpg", ".jpeg", ".png", ".bmp", ".pgm")
DETECT_SIZE  = 320    # RetinaFace input size — 320 enough hai, 640 slow
ALIGNED_SIZE = (112, 112)
SAVE_QUALITY = 90
NUM_WORKERS  = 4      # ThreadPoolExecutor workers

def maybe_mount_drive():
    is_colab = "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ
    if is_colab:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)

def ensure_deps():
    try:
        from retinaface import RetinaFace; from skimage.transform import SimilarityTransform
    except:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                               "retina-face==0.0.17", "scikit-image"])

def build_index(zip_ref):
    index = {}
    for name in zip_ref.namelist():
        n = name.replace("\\", "/").strip("/")
        if not n or n.endswith("/") or "__MACOSX" in n: continue
        if not n.lower().endswith(IMAGE_EXTS): continue
        parts = n.split("/")
        if len(parts) < 2: continue
        index.setdefault(parts[-2], []).append(n)
    return index

# RetinaFace ek baar load karo — GLOBAL
_retina = None
def get_retina():
    global _retina
    if _retina is None:
        from retinaface import RetinaFace
        _retina = RetinaFace
    return _retina

def align_image(img_bgr):
    from skimage.transform import SimilarityTransform

    # Resize for fast detection
    h, w = img_bgr.shape[:2]
    scale = DETECT_SIZE / max(h, w)
    if scale < 1.0:
        small = cv2.resize(img_bgr, (int(w*scale), int(h*scale)))
    else:
        small = img_bgr
        scale = 1.0

    RF = get_retina()
    detections = RF.detect_faces(small)
    if not isinstance(detections, dict) or not detections:
        return None

    # Largest face
    best, best_area = None, -1
    for face in detections.values():
        x1,y1,x2,y2 = face["facial_area"]
        area = (x2-x1)*(y2-y1)
        if area > best_area:
            best_area = area
            best = face

    landmarks = best.get("landmarks", {})
    REF = np.float32([[38.29,51.70],[73.53,51.50],[56.02,71.74],[41.55,92.37],[70.73,92.20]])

    try:
        src = np.float32([
            landmarks["left_eye"], landmarks["right_eye"], landmarks["nose"],
            landmarks["mouth_left"], landmarks["mouth_right"]
        ]) / scale   # scale back to original coords
        tform = SimilarityTransform()
        tform.estimate(src, REF)
        aligned = cv2.warpAffine(img_bgr, tform.params[:2], (112,112), flags=cv2.INTER_LINEAR)
    except:
        # Fallback: crop
        x1,y1,x2,y2 = [int(c/scale) for c in best["facial_area"]]
        H,W = img_bgr.shape[:2]
        px,py = int((x2-x1)*0.15), int((y2-y1)*0.15)
        crop = img_bgr[max(0,y1-py):min(H,y2+py), max(0,x1-px):min(W,x2+px)]
        if crop.size == 0: return None
        aligned = cv2.resize(crop, ALIGNED_SIZE)

    return aligned

def process_person(args):
    zip_path, person, img_paths, out_dir = args
    saved, failed = 0, 0
    person_dir = os.path.join(out_dir, person)
    os.makedirs(person_dir, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        for img_path in img_paths:
            fname = os.path.splitext(os.path.basename(img_path))[0] + ".jpg"
            out_path = os.path.join(person_dir, fname)
            if os.path.exists(out_path):
                saved += 1
                continue
            try:
                data = zf.read(img_path)
                arr  = np.frombuffer(data, dtype=np.uint8)
                img  = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is None: raise ValueError("decode failed")
                aligned = align_image(img)
                if aligned is None: raise ValueError("no face")
                cv2.imwrite(out_path, aligned, [cv2.IMWRITE_JPEG_QUALITY, SAVE_QUALITY])
                saved += 1
            except:
                failed += 1

    return person, saved, failed

def main():
    maybe_mount_drive()
    ensure_deps()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(DRIVE_DIR, exist_ok=True)

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        index = build_index(zf)

    all_people = sorted(index.keys())
    print(f"Subjects: {len(all_people)}, Images: {sum(len(v) for v in index.values())}")

    # Already done subjects skip karo
    remaining = [p for p in all_people
                 if not os.path.isdir(os.path.join(OUTPUT_DIR, p))
                 or len(os.listdir(os.path.join(OUTPUT_DIR, p))) == 0]
    print(f"Remaining: {len(remaining)} subjects\n")

    args_list = [(ZIP_PATH, p, index[p], OUTPUT_DIR) for p in remaining]

    total_saved = total_failed = 0
    # NOTE: RetinaFace GPU use karta hai, isliye workers=1 best hai GPU pe
    # CPU only ho toh workers=2 try karo
    with ThreadPoolExecutor(max_workers=1) as executor:
        futures = {executor.submit(process_person, a): a[1] for a in args_list}
        with tqdm(total=len(remaining), desc="Aligning", unit="person") as pbar:
            for future in as_completed(futures):
                person, saved, failed = future.result()
                total_saved  += saved
                total_failed += failed
                pbar.set_postfix(saved=total_saved, failed=total_failed)
                pbar.update(1)

                # Har person ke baad Drive pe sync karo
                person_local = os.path.join(OUTPUT_DIR, person)
                person_drive = os.path.join(DRIVE_DIR, person)
                if not os.path.exists(person_drive):
                    import shutil
                    shutil.copytree(person_local, person_drive)

    print(f"\nDone! Saved: {total_saved}, Failed: {total_failed}")
    print(f"Output: {DRIVE_DIR}")

if __name__ == "__main__":
    main()