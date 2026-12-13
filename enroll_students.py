import os
import cv2
import pickle
import numpy as np
from insightface.app import FaceAnalysis

# 1. InsightFace model load karein (pehle run par buffalo_l model auto-download hoga)
app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640, 640))

DATASET_DIR = "dataset"
OUTPUT_FILE = "embeddings.pkl"

student_db = {}

for folder_name in os.listdir(DATASET_DIR):
    folder_path = os.path.join(DATASET_DIR, folder_name)
    if not os.path.isdir(folder_path):
        continue

    # RollNo aur Name split karein
    parts = folder_name.split("_", 1)
    roll_no = parts[0]
    name = parts[1] if len(parts) > 1 else folder_name

    embeddings_list = []

    for img_file in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_file)
        img = cv2.imread(img_path)
        if img is None:
            continue

        faces = app.get(img)
        if len(faces) == 0:
            print(f"[WARNING] Face nahi mila: {img_path}")
            continue
        if len(faces) > 1:
            print(f"[WARNING] 1 se zyada faces mile (skipping): {img_path}")
            continue

        # Normalized embedding store karein
        embeddings_list.append(faces[0].normed_embedding)

    if embeddings_list:
        # Sabhi photos ki embedding ka average nikalke normalize karein
        mean_emb = np.mean(embeddings_list, axis=0)
        mean_emb = mean_emb / np.linalg.norm(mean_emb)

        student_db[roll_no] = {
            "name": name,
            "embedding": mean_emb
        }
        print(f"[OK] Enrolled: {roll_no} - {name} ({len(embeddings_list)} photos)")
    else:
        print(f"[ERROR] Koi valid photo nahi mili: {folder_name}")

with open(OUTPUT_FILE, "wb") as f:
    pickle.dump(student_db, f)

print(f"\nDone! Total {len(student_db)} students '{OUTPUT_FILE}' mein save ho gaye.")