import time
import cv2
from app.face_engine import FaceEngine

THRESHOLD = 0.45


def main():
    print("[1/2] Loading InsightFace model (buffalo_sc)...")
    engine = FaceEngine()

    print("[2/2] Opening webcam...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Webcam not found! Check camera permissions or index.")
        return

    # لیست موقت در RAM (دقیقاً همون چالشی که آخر جلسه به استاد می‌گی!)
    known_faces = []
    last_print = 0.0

    print("\n--- POC READY ---")
    print("Press 'e' to Enroll your face in RAM (Zero-Training)")
    print("Press 'r' to Reset enrolled faces")
    print("Press 'q' to Quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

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

            # چاپ عدد شباهت در ترمینال هر نیم ثانیه (برای نشون دادن به استاد)
            if now - last_print > 0.5:
                status = "MATCH" if match else "NO MATCH"
                print(f"[{status}] Cosine Similarity: {score:.4f} | Threshold: {THRESHOLD}")
                last_print = now

        # راهنمای کلیدها روی تصویر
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