import cv2
import re
import time
from ultralytics import YOLO
import pytesseract
from collections import Counter
import psycopg2
from psycopg2 import pool


class ANPR:
    def __init__(self, model_path="anpr_best.pt"):
        self.model = YOLO(model_path)

        pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

        # performance (balanced)
        self.frame_skip = 2
        self.frame_count = 0

        # plate handling
        self.current_plate = None
        self.display_plate = None

        self.verify_buffer = []
        self.buffer_size = 4

        # lock system
        self.plate_locked = False
        self.locked_plate = None

        # DB control
        self.last_saved = ""
        self.last_saved_time = 0
        self.cooldown = 5

        DB_URL = "postgresql://neondb_owner:npg_T8bhfCs5tZeI@ep-red-mode-amjsx3r0.c-5.us-east-1.aws.neon.tech/neondb?sslmode=require"

        self.db_pool = psycopg2.pool.SimpleConnectionPool(
            1, 5,
            dsn=DB_URL,
            sslmode="require"
        )

        print("✅ Stable ANPR Ready")

    # ---------------- DB ----------------
    def save_to_db(self, plate):
        now = time.time()

        if plate == self.last_saved and (now - self.last_saved_time < self.cooldown):
            return False

        conn = self.db_pool.getconn()
        try:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO plates (plate_text)
                VALUES (%s)
                ON CONFLICT (plate_text) DO NOTHING
                """,
                (plate,)
            )
            conn.commit()

            self.last_saved = plate
            self.last_saved_time = now

            print("💾 Saved:", plate)
            return True

        except Exception as e:
            print("❌ DB Error:", e)
            return False

        finally:
            self.db_pool.putconn(conn)

    # ---------------- RESET ----------------
    def reset(self):
        print("🔄 Ready for next vehicle")
        self.verify_buffer.clear()
        self.plate_locked = False
        self.locked_plate = None

    # ---------------- TEXT ----------------
    def normalize(self, text):
        text = text.upper()
        text = re.sub(r'[^A-Z0-9]', '', text)

        text = text.replace("O", "0")
        text = text.replace("I", "1")
        text = text.replace("Z", "2")
        text = text.replace("S", "5")

        return text

    def extract_valid_plate(self, text):
        pattern = r'[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}'
        match = re.search(pattern, text)
        return match.group(0) if match else None

    def is_similar(self, a, b):
        if not a or not b:
            return False
        matches = sum(1 for x, y in zip(a, b) if x == y)
        return matches / max(len(a), len(b)) > 0.6

    def is_different(self, a, b):
        if not a or not b:
            return True
        matches = sum(1 for x, y in zip(a, b) if x == y)
        return matches / max(len(a), len(b)) < 0.4

    # ---------------- OCR ----------------
    def extract_text(self, roi):
        if roi.size == 0:
            return ""

        roi = cv2.resize(roi, None, fx=2.5, fy=2.5)

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 11, 17, 17)

        _, thresh = cv2.threshold(
            gray, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        text = pytesseract.image_to_string(
            thresh,
            config='--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
        )

        return text.strip()

    # ---------------- VERIFY ----------------
    def verify_and_save(self, plate):
        self.verify_buffer.append(plate)

        if len(self.verify_buffer) > self.buffer_size:
            self.verify_buffer.pop(0)

        counter = Counter(self.verify_buffer)
        best_plate, count = counter.most_common(1)[0]

        print("🧠 Buffer:", self.verify_buffer)

        # simple and stable rule
        if count >= 2:
            if self.is_similar(best_plate, self.last_saved):
                return

            print("🔥 CONFIRMED:", best_plate)

            if self.save_to_db(best_plate):
                self.reset()

    # ---------------- MAIN ----------------
    def run(self, ip_url):
        cap = cv2.VideoCapture(ip_url)

        if not cap.isOpened():
            print("❌ Camera not opened")
            return

        print("🚀 STABLE ANPR RUNNING")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (640, 480))
            display = frame.copy()

            self.frame_count += 1

            if self.frame_count % self.frame_skip == 0:
                results = self.model.predict(frame, conf=0.4, verbose=False)

                if results and results[0].boxes is not None:
                    boxes = results[0].boxes.xyxy.cpu().numpy()

                    for bbox in boxes:
                        x1, y1, x2, y2 = map(int, bbox)
                        roi = frame[y1:y2, x1:x2]

                        raw = self.extract_text(roi)
                        text = self.normalize(raw)
                        plate = self.extract_valid_plate(text)

                        if plate:
                            # ⚡ instant display
                            self.display_plate = plate
                            print("⚡ Instant:", plate)

                            # 🔒 lock / switch
                            if not self.plate_locked:
                                self.locked_plate = plate
                                self.plate_locked = True

                            elif self.is_different(plate, self.locked_plate):
                                print("🚗 New vehicle:", plate)
                                self.locked_plate = plate
                                self.verify_buffer.clear()

                            # 🎯 verify
                            if self.is_similar(plate, self.locked_plate):
                                self.verify_and_save(plate)

                        cv2.rectangle(display, (x1,y1),(x2,y2),(0,255,0),2)

            # display
            if self.display_plate:
                cv2.putText(display, self.display_plate, (20,40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

            cv2.imshow("ANPR", display)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    ip_camera_url = "http://172.20.50.202:8080/video"

    anpr = ANPR("anpr_best.pt")
    anpr.run(ip_camera_url)