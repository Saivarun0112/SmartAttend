import os
import re
import cv2
import numpy as np
from insightface.app import FaceAnalysis

DATA_DIR = os.path.join("data", "student_embeddings")
os.makedirs(DATA_DIR, exist_ok=True)


def enroll_student(student_id):

    if not re.fullmatch(r"[A-Za-z0-9_-]+", student_id):
        return False, "Invalid Student ID."

    save_path = os.path.join(DATA_DIR, f"{student_id}.npz")
    samples = []

    if os.path.exists(save_path):
        with np.load(save_path, allow_pickle=False) as old:
            samples = list(old["embeddings"].astype(np.float32))

    print("Loading Face Recognition Model...")

    app = FaceAnalysis(
        name="buffalo_l",
        providers=["CPUExecutionProvider"]
    )
    app.prepare(ctx_id=-1, det_size=(640, 640))

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        return False, "Could not open camera."

    message = "S = Capture | Q = Finish"

    try:
        while True:
            ok, frame = camera.read()

            if not ok:
                break

            faces = app.get(frame)

            for face in faces:
                x1, y1, x2, y2 = map(int, face.bbox)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            cv2.putText(
                frame,
                f"{student_id} | Samples: {len(samples)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame, message, (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2
            )

            cv2.imshow("SmartAttend - Student Enrollment", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("s"):
                if len(faces) == 1:
                    embedding = np.asarray(
                        faces[0].normed_embedding,
                        dtype=np.float32
                    )
                    samples.append(embedding.copy())
                    print("Captured sample:", len(samples))
                else:
                    print("Show exactly one face.")

            elif key == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()

    if samples:
        np.savez_compressed(
            save_path,
            student_id=np.array(student_id),
            embeddings=np.stack(samples).astype(np.float32)
        )
        return True, f"Successfully enrolled {student_id}. Samples: {len(samples)}"

    return False, "No face samples captured."