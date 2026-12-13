import os  
import csv  
import cv2  
import time  
import pickle  
import difflib  
import requests  
import gspread  
import numpy as np  
from PIL import Image  
from datetime import datetime  
from google.oauth2.service_account import Credentials  
from insightface.app import FaceAnalysis  
  
# --- Configuration ---  
DEFAULT_IP = "192.168.0.139"  
SHEET_NAME = "Smart_Attendance"  
THRESHOLD = 0.45  
BACKUP_CSV = "attendance_backup.csv"  
CAPTURE_DIR = "captures"  
  
os.makedirs(CAPTURE_DIR, exist_ok=True)  
  
# 1. Load Student Embeddings & InsightFace Model  
with open("embeddings.pkl", "rb") as f:  
    student_db = pickle.load(f)  
  
face_app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])  
face_app.prepare(ctx_id=-1, det_size=(1024, 1024))  
  
# 2. Select Input Mode & Subject  
print("=== Smart Attendance System ===")  
print("1. IP Camera / Mobile IP Webcam")  
print("2. Laptop / MacBook Camera (Direct Webcam Capture)")  
print("3. Upload Photo File (JPG, PNG, WEBP, BMP, TIFF, etc.)")  
mode = input("Select mode (1, 2, or 3): ").strip()  
subject = input("Enter subject name (e.g., IoT Lab): ").strip() or "General"  
  
frame = None  
  
# 3. Capture or Load Image  
if mode == "2":  
    print("Opening camera... Press SPACE to capture, or ESC to cancel.")  
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)  
    if not cap.isOpened():  
        cap = cv2.VideoCapture(0)  
  
    if not cap.isOpened():  
        print("[ERROR] Unable to access the camera.")  
        exit()  
  
    while True:  
        ret, live_frame = cap.read()  
        if not ret:  
            print("[ERROR] Failed to read frame from camera.")  
            break  
  
        preview = live_frame.copy()  
        cv2.putText(preview, "SPACE = Capture | ESC = Cancel", (15, 30),  
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)  
        cv2.imshow("Smart Attendance - Camera Preview", preview)  
  
        key = cv2.waitKey(1) & 0xFF  
        if key == 32:  # SPACE  
            frame = live_frame  
            break  
        elif key == 27:  # ESC  
            break  
  
    cap.release()  
    cv2.destroyAllWindows()  
    if frame is None:  
        print("Capture cancelled.")  
        exit()  
  
elif mode == "3":  
    photo_path = ""  
    try:  
        from tkinter import Tk, filedialog  
        print("Opening file picker...")  
        root = Tk()  
        root.withdraw()  
        root.attributes("-topmost", True)  
        photo_path = filedialog.askopenfilename(  
            title="Select Classroom Photo",  
            filetypes=[  
                ("All Image Files", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),  
                ("All Files", "*.*")  
            ]  
        )  
        root.destroy()  
    except Exception:  
        pass  
  
    if not photo_path:  
        photo_path = input("Enter or drag-and-drop the photo file path: ").strip().strip('"').strip("'")  
  
    if not photo_path or not os.path.exists(photo_path):  
        print("[ERROR] No valid photo selected.")  
        exit()  
  
    frame = cv2.imread(photo_path)  
    if frame is None:  
        try:  
            pil_img = Image.open(photo_path).convert("RGB")  
            frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)  
        except Exception as e:  
            print(f"[ERROR] Unable to read image format: {e}")  
            exit()  
  
else:  
    ip = input(f"Enter IP Webcam address (Press Enter for {DEFAULT_IP}): ").strip() or DEFAULT_IP  
    CAMERA_URL = f"http://{ip}:8080/shot.jpg"  
    print("Fetching image from IP camera...")  
    try:  
        resp = requests.get(CAMERA_URL, timeout=15)  
        img_arr = np.frombuffer(resp.content, dtype=np.uint8)  
        frame = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)  
        if frame is None:  
            print("[ERROR] Received invalid image from camera.")  
            exit()  
    except Exception as e:  
        print(f"[ERROR] Camera connection failed: {e}")  
        exit()  
  
# 4. Detect & Match Faces  
faces = face_app.get(frame)  
now = datetime.now()  
date_str = now.strftime("%Y-%m-%d")  
time_str = now.strftime("%H:%M:%S")  
file_time_str = now.strftime("%H-%M-%S")  
day_str = now.strftime("%A")  
  
rows_to_push = []  
seen_rolls = set()  
  
for face in faces:  
    emb = face.normed_embedding  
    best_match = None  
    best_score = -1.0  
  
    for roll_no, sdata in student_db.items():  
        score = float(np.dot(emb, sdata["embedding"]))  
        if score > best_score:  
            best_score = score  
            best_match = (roll_no, sdata["name"])  
  
    x1, y1, x2, y2 = face.bbox.astype(int)  
  
    if best_score >= THRESHOLD and best_match is not None:  
        roll_no, name = best_match  
        color = (0, 255, 0)  
        label = f"{roll_no} {name} ({best_score:.2f})"  
        if roll_no not in seen_rolls:  
            seen_rolls.add(roll_no)  
            rows_to_push.append([  
                date_str, time_str, subject, roll_no, name, "Present", f"{best_score:.2f}"  
            ])  
    else:  
        color = (0, 0, 255)  
        label = f"Unknown ({best_score:.2f})"  
  
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)  
    cv2.putText(frame, label, (x1, max(y1 - 10, 20)),  
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)  
  
# Save Unique Annotated Image (date_Subject_Time_day_imageN.jpg)  
safe_subject = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in subject)  
img_num = len([f for f in os.listdir(CAPTURE_DIR) if f.lower().endswith(".jpg")]) + 1  
while True:  
    img_filename = f"{date_str}_{safe_subject}_{file_time_str}_{day_str}_image{img_num}.jpg"  
    img_path = os.path.join(CAPTURE_DIR, img_filename)  
    if not os.path.exists(img_path):  
        break  
    img_num += 1  
  
cv2.imwrite(img_path, frame)  
print(f"\nAnnotated image saved: {img_path}")  
print(f"Total Faces Detected: {len(faces)} | Matched Students: {len(rows_to_push)}")  
for r in rows_to_push:  
    print(f"  -> {r[3]}: {r[4]} (Confidence: {r[6]})")  
  
# 5. Smart Manual Entry (with Fuzzy Auto-Correct)  
while True:  
    query = input("\nEnter student Name or Roll No to add manually (press Enter to finish): ").strip()  
    if not query:  
        break  
  
    m_roll, m_name = None, None  
    if query in student_db:  
        m_roll, m_name = query, student_db[query]["name"]  
    else:  
        roll_hits = [(r, s["name"]) for r, s in student_db.items() if query.lower() in r.lower()]  
        name_map = {s["name"].lower(): (r, s["name"]) for r, s in student_db.items()}  
        fuzzy_hits = difflib.get_close_matches(query.lower(), name_map.keys(), n=1, cutoff=0.4)  
  
        if roll_hits:  
            m_roll, m_name = roll_hits[0]  
        elif fuzzy_hits:  
            m_roll, m_name = name_map[fuzzy_hits[0]]  
  
    if m_roll and m_name:  
        print(f"  Auto-matched: {m_roll} - {m_name}")  
    else:  
        print("  No match found in database.")  
        m_roll = input("  Enter Roll No: ").strip()  
        m_name = query  
  
    if m_roll and m_name and m_roll not in seen_rolls:  
        seen_rolls.add(m_roll)  
        rows_to_push.append([date_str, time_str, subject, m_roll, m_name, "Present", "Manual"])  
        print(f"  Added: {m_roll} - {m_name}")  
    elif m_roll in seen_rolls:  
        print(f"  Already marked: {m_roll} - {m_name}")  
  
# 6. Save Local CSV Backup + Upload to Google Sheets (3 Retries)  
if rows_to_push:  
    file_exists = os.path.isfile(BACKUP_CSV)  
    with open(BACKUP_CSV, mode="a", newline="", encoding="utf-8") as f:  
        writer = csv.writer(f)  
        if not file_exists:  
            writer.writerow(["Date", "Time", "Subject", "Roll No", "Name", "Status", "Confidence"])  
        writer.writerows(rows_to_push)  
  
    SCOPES = [  
        "https://www.googleapis.com/auth/spreadsheets",  
        "https://www.googleapis.com/auth/drive"  
    ]  
    for attempt in range(1, 4):  
        try:  
            creds = Credentials.from_service_account_file("credentials.json", scopes=SCOPES)  
            sheet = gspread.authorize(creds).open(SHEET_NAME).sheet1  
            sheet.append_rows(rows_to_push)  
            print("\nSuccess: Attendance saved to Google Sheets and local CSV.")  
            break  
        except Exception as e:  
            print(f"[Attempt {attempt}/3] Retrying Google Sheets upload... ({e})")  
            time.sleep(2)  
    else:  
        print("\n[WARNING] Google Sheets upload failed after 3 attempts. Data is safely backed up in 'attendance_backup.csv'.")  
else:  
    print("\nNo registered students detected or added.")  
