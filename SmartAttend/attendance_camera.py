import os
import time
import cv2
import numpy as np

from datetime import datetime
from insightface.app import FaceAnalysis

from database import (
    get_students_by_section,
    save_attendance_record,
    update_class_status
)


# =====================================================
# CONFIGURATION
# =====================================================

DATA_DIR = os.path.join("data", "student_embeddings")

SIMILARITY_THRESHOLD = 0.40
ATTENDANCE_THRESHOLD = 70.0

WINDOW_NAME = "SmartAttend - Classroom Attendance"


# =====================================================
# FORMAT DURATION
# =====================================================

def format_duration(seconds):
    seconds = max(0, int(round(seconds)))

    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)

    if hours:
        return f"{hours} hr {minutes} min {secs} sec"

    if minutes:
        return f"{minutes} min {secs} sec"

    return f"{secs} sec"


# =====================================================
# CAMERA ATTENDANCE FUNCTION
# =====================================================

def run_attendance_camera(session_id, section, planned_duration):

    print("\n========================================")
    print("SMARTATTEND CAMERA INITIALIZING")
    print("Session ID:", session_id)
    print("Section:", section)
    print("Duration:", format_duration(planned_duration))
    print("========================================\n")

    # -------------------------------------------------
    # STEP 1: LOAD SECTION STUDENTS
    # -------------------------------------------------

    students = get_students_by_section(section)

    if not students:
        print("No students enrolled in this section.")
        update_class_status(session_id, "Failed")
        return

    student_ids = [student[0] for student in students]

    total_enrolled = len(student_ids)

    print("Total Enrolled Students:", total_enrolled)

    # -------------------------------------------------
    # STEP 2: LOAD FACE EMBEDDINGS
    # -------------------------------------------------

    student_samples = {}

    for student_id in student_ids:

        path = os.path.join(
            DATA_DIR,
            f"{student_id}.npz"
        )

        if not os.path.exists(path):
            print(f"Warning: No face data found for {student_id}")
            continue

        try:
            with np.load(path, allow_pickle=False) as data:

                embeddings = np.asarray(
                    data["embeddings"],
                    dtype=np.float32
                )

            if embeddings.ndim != 2 or len(embeddings) == 0:
                print(f"Invalid face data: {student_id}")
                continue

            norms = np.linalg.norm(
                embeddings,
                axis=1,
                keepdims=True
            )

            embeddings = embeddings / np.maximum(norms, 1e-12)

            student_samples[student_id] = embeddings

            print(f"Loaded face data: {student_id}")

        except Exception as error:
            print(f"Could not load {student_id}: {error}")

    if not student_samples:
        print("No valid face embeddings found for this section.")
        update_class_status(session_id, "Failed")
        return

    # -------------------------------------------------
    # STEP 3: LOAD FACE RECOGNITION MODEL
    # -------------------------------------------------

    print("\nLoading InsightFace model...")

    face_app = FaceAnalysis(
        name="buffalo_l",
        providers=["CPUExecutionProvider"]
    )

    face_app.prepare(
        ctx_id=-1,
        det_size=(640, 640)
    )

    print("Face recognition model loaded.")

    # -------------------------------------------------
    # STEP 4: OPEN EXTERNAL CAMERA
    # -------------------------------------------------

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():

        print("Could not open classroom camera.")
        camera.release()
        update_class_status(session_id, "Failed")
        return

    # -------------------------------------------------
    # STEP 5: INITIALIZE SESSION
    # -------------------------------------------------

    recording_start_clock = datetime.now()
    recording_start_mono = time.monotonic()

    total_seconds = {
        student_id: 0.0
        for student_id in student_ids
    }

    active_since = {}

    stop_requested = False
    stop_reason = "Duration Completed"

    # -------------------------------------------------
    # STEP 6: STOP BUTTON
    # -------------------------------------------------

    def mouse_callback(event, x, y, flags, param):

        nonlocal stop_requested

        if event == cv2.EVENT_LBUTTONDOWN:

            if 20 <= x <= 180 and 80 <= y <= 130:
                stop_requested = True

    cv2.namedWindow(WINDOW_NAME)

    cv2.setMouseCallback(
        WINDOW_NAME,
        mouse_callback
    )

    print("\nCLASS SESSION STARTED")
    print("Press Q or click STOP CLASS to finish manually.")

    # -------------------------------------------------
    # STEP 7: RECOGNITION AND TIME TRACKING
    # -------------------------------------------------

    try:

        while True:

            current_time = time.monotonic()

            elapsed_time = (
                current_time - recording_start_mono
            )

            remaining_time = max(
                0,
                planned_duration - elapsed_time
            )

            # Automatic stop
            if elapsed_time >= planned_duration:

                stop_reason = "Duration Completed"
                print("\nScheduled class duration completed.")
                break

            # Manual stop
            if stop_requested:

                stop_reason = "Manual Stop"
                print("\nClass stopped manually.")
                break

            ok, frame = camera.read()

            if not ok:

                stop_reason = "Camera Error"
                print("Could not read camera frame.")
                break

            frame_time = time.monotonic()

            faces = face_app.get(frame)

            recognized_this_frame = set()

            # -----------------------------------------
            # FACE RECOGNITION
            # -----------------------------------------

            for face in faces:

                x1, y1, x2, y2 = map(
                    int,
                    face.bbox
                )

                query = np.asarray(
                    face.normed_embedding,
                    dtype=np.float32
                )

                query_norm = np.linalg.norm(query)

                best_id = "Unknown"
                best_score = -1.0

                if query_norm > 1e-12:

                    query = query / query_norm

                    for student_id, samples in student_samples.items():

                        scores = samples @ query

                        score = float(np.max(scores))

                        if score > best_score:

                            best_score = score
                            best_id = student_id

                if best_score >= SIMILARITY_THRESHOLD:

                    label = f"{best_id} ({best_score:.2f})"
                    color = (0, 200, 0)

                    recognized_this_frame.add(best_id)

                else:

                    label = f"Unknown ({best_score:.2f})"
                    color = (0, 0, 255)

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2
                )

            # -----------------------------------------
            # STUDENT TIME TRACKING
            # -----------------------------------------

            for student_id in recognized_this_frame:

                if student_id not in active_since:

                    active_since[student_id] = frame_time

            for student_id in list(active_since.keys()):

                if student_id not in recognized_this_frame:

                    total_seconds[student_id] += (
                        frame_time - active_since[student_id]
                    )

                    del active_since[student_id]

            # -----------------------------------------
            # DISPLAY STUDENT TIME
            # -----------------------------------------

            y_position = 160

            for student_id in sorted(total_seconds):

                current_total = total_seconds[student_id]

                if student_id in active_since:

                    current_total += (
                        frame_time - active_since[student_id]
                    )

                cv2.putText(
                    frame,
                    f"{student_id}: {format_duration(current_total)}",
                    (10, y_position),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.60,
                    (255, 255, 0),
                    2
                )

                y_position += 27

            # -----------------------------------------
            # DISPLAY CLASS INFORMATION
            # -----------------------------------------

            cv2.putText(
                frame,
                f"Enrolled Students: {total_enrolled}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Time Remaining: {format_duration(remaining_time)}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

            # -----------------------------------------
            # STOP BUTTON
            # -----------------------------------------

            cv2.rectangle(
                frame,
                (20, 80),
                (180, 130),
                (0, 0, 255),
                -1
            )

            cv2.putText(
                frame,
                "STOP CLASS",
                (35, 112),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):

                stop_reason = "Manual Stop"
                break

            if cv2.getWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_VISIBLE
            ) < 1:

                stop_reason = "Window Closed"
                break

    finally:

        recording_end_clock = datetime.now()
        recording_end_mono = time.monotonic()

        actual_duration = max(
            0.0,
            recording_end_mono - recording_start_mono
        )

        # Finish active student timers
        for student_id, start_time in list(active_since.items()):

            total_seconds[student_id] += (
                recording_end_mono - start_time
            )

        active_since.clear()

        camera.release()
        cv2.destroyAllWindows()

    # -------------------------------------------------
    # STEP 8: CALCULATE AND SAVE ATTENDANCE
    # -------------------------------------------------

    present_count = 0
    absent_count = 0

    attendance_records = []

    for student_id in sorted(total_seconds):

        recognized_time = total_seconds[student_id]

        if actual_duration > 0:

            percentage = (
                recognized_time / actual_duration
            ) * 100

        else:

            percentage = 0.0

        percentage = min(percentage, 100.0)

        if percentage > ATTENDANCE_THRESHOLD:

            status = "PRESENT"
            present_count += 1

        else:

            status = "ABSENT"
            absent_count += 1

        save_attendance_record(
            session_id,
            student_id,
            recognized_time,
            percentage,
            status
        )

        attendance_records.append({
            "student_id": student_id,
            "recognized_time": recognized_time,
            "percentage": percentage,
            "status": status
        })

    # -------------------------------------------------
    # STEP 9: UPDATE CLASS STATUS
    # -------------------------------------------------

    if stop_reason == "Camera Error":
        update_class_status(session_id, "Failed")
    else:
        update_class_status(session_id, "Completed")

    # -------------------------------------------------
    # STEP 10: FINAL REPORT
    # -------------------------------------------------

    print("\n")
    print("=" * 75)

    print("                 SMARTATTEND ATTENDANCE REPORT")

    print("=" * 75)

    print("Session ID       :", session_id)
    print("Section          :", section)

    print(
        "Class Started    :",
        recording_start_clock.strftime("%Y-%m-%d %I:%M:%S %p")
    )

    print(
        "Class Ended      :",
        recording_end_clock.strftime("%Y-%m-%d %I:%M:%S %p")
    )

    print("Planned Duration :", format_duration(planned_duration))
    print("Actual Duration  :", format_duration(actual_duration))
    print("Stop Reason      :", stop_reason)

    print("-" * 75)

    print(
        f"Enrolled: {total_enrolled} | "
        f"Present: {present_count} | "
        f"Absent: {absent_count}"
    )

    print("=" * 75)

    print(
        f"{'STUDENT ID':<15}"
        f"{'RECOGNIZED TIME':<22}"
        f"{'PERCENTAGE':<15}"
        f"{'STATUS'}"
    )

    print("-" * 75)

    for record in attendance_records:

        print(
            f"{record['student_id']:<15}"
            f"{format_duration(record['recognized_time']):<22}"
            f"{record['percentage']:.2f}%{'':<10}"
            f"{record['status']}"
        )

    print("=" * 75)
    print("Attendance saved successfully!")