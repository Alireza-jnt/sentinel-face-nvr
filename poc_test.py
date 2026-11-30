import sys
import time
from urllib.parse import urlparse

import cv2
from app.face_engine import FaceEngine

THRESHOLD = 0.45


def parse_source(raw_source: str):
    src = raw_source.strip()
    if not src or src == "0":
        return 0
    if src.isdigit():
        return int(src)

    # اگر کاربر لینک IP Webcam رو بدون /video وارد کرد، خودکار اضافه کن
    if src.startswith(("http://", "https://")):
        parsed = urlparse(src)
        if parsed.path in ("", "/"):
            src = src.rstrip("/") + "/video"
            print(f"[INFO] Auto-appended '/video' -> {src}")

    return src


def main():
    # امکان دادن آدرس هم از طریق آرگومان ترمینال و هم سوال مستقیم
    if len(sys.argv) > 1:
        raw_source = sys.argv[1]
    else:
        raw_source = input(
            "Enter IP Webcam URL (e.g. http://192.168.1.5:8080/video) or press Enter for Webcam [0]: "
        )

    source = parse_source(raw_source)

    print("[1/2] Loading InsightFace model (buffalo_sc)...")
    engine = FaceEngine()

    print(f"[2/2] Connecting to video source: {source} ...")
    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print(f"ERROR: Could not open video source: {source}")
        print("Check that your phone and PC are on the same Wi-Fi and IP Webcam server is started.")
        return

    known_faces = []
    last_print = 0.0

    print("\n--- POC READY ---")
    print("Press 'e' to Enroll your face in RAM (Zero-Training)")
    print("Press 'r' to Reset enrolled faces")
    print("Press 'q' to Quit\n")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("Stream interrupted or failed to grab frame.")
            break

        # کوچک‌سازی فریم‌های خیلی بزرگ گوشی برای سرعت بیشتر و جا شدن در صفحه
        h, w = frame.shape[:2]
        if w > 960:
            scale = 960.0 / w
            frame = cv2.resize(frame, (960, int(h * scale)))

        detections = engine.detect_and_embed(frame)
        now = time.time()

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            emb = det["embedding"]
            match, score = engine.match_face(emb, known_faces, THRESHOLD)

            if match is not None:
                color = (0, 220, 0)  # سبز
                label = f"{match['name']} ({score:.2f})"
            else:
                color = (0, 0, 230)  # قرمز
                label = f"UNKNOWN ({score:.2f})"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                label,
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
            )

            if now - last_print > 0.5:
                status = "MATCH" if match else "NO MATCH"
                print(f"[{status}] Cosine Similarity: {score:.4f} | Threshold: {THRESHOLD}")
                last_print = now

        cv2.putText(
            frame,
            "Keys: [E] Enroll  [R] Reset  [Q] Quit",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

        cv2.imshow("Week 1 - Face Recognition POC", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("e"):
            if detections:
                known_faces.append(
                    {
                        "name": f"User_{len(known_faces) + 1}",
                        "embedding": detections[0]["embedding"],
                    }
                )
                print(f"\n>>> Enrolled User_{len(known_faces)} in RAM! (Zero-Training)\n")
            else:
                print("\n>>> No face detected to enroll!\n")

        elif key == ord("r"):
            known_faces.clear()
            print("\n>>> RAM Cleared! All faces removed.\n")

        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()