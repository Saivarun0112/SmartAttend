import os
from flask import Flask, render_template, request, redirect, url_for

from camera import enroll_student
from attendance_camera import run_attendance_camera

from database import (
    initialize_database,
    save_student,
    get_all_students,
    save_class,
    get_all_classes,
    get_class_by_id,
    update_class_status,
    delete_class,
    delete_student,
    get_attendance_history,
    delete_attendance_record,
    delete_class_attendance,
    delete_all_attendance,
    delete_completed_class,
    save_attendance_record,
    get_students_by_section
)

from scheduler import (
    start_scheduler,
    schedule_class,
    cancel_class
)


app = Flask(__name__)

initialize_database()


# ---------------------------------
# HOME PAGE
# ---------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# ---------------------------------
# STUDENT ENROLLMENT
# ---------------------------------

@app.route("/enrollment")
def enrollment():
    return render_template("enrollment.html")


@app.route("/enroll", methods=["POST"])
def enroll():

    student_id = request.form.get("student_id", "").strip()
    student_name = request.form.get("student_name", "").strip()
    section = request.form.get("section", "").strip()

    if not student_id or not student_name or not section:
        return "Please fill in all student details."

    success, message = enroll_student(student_id)

    if success:
        save_student(student_id, student_name, section)

    return f"""
        <h2>{message}</h2>
        <a href="/enrollment">Back to Enrollment</a><br><br>
        <a href="/students">View Students</a><br><br>
        <a href="/">Dashboard</a>
    """


# ---------------------------------
# VIEW STUDENTS
# ---------------------------------

@app.route("/students")
def students():

    student_list = get_all_students()

    return render_template(
        "students.html",
        students=student_list
    )


# ---------------------------------
# DELETE ENROLLED STUDENT
# ---------------------------------

@app.route("/delete-student/<student_id>", methods=["POST"])
def delete_student_route(student_id):

    student_list = get_all_students()

    student_exists = any(
        student[0] == student_id
        for student in student_list
    )

    if not student_exists:
        return "Student not found."

    embedding_path = os.path.join(
        "data",
        "student_embeddings",
        f"{student_id}.npz"
    )

    if os.path.exists(embedding_path):
        os.remove(embedding_path)

    delete_student(student_id)

    print(f"Student {student_id} deleted successfully.")

    return redirect(url_for("students"))


# ---------------------------------
# AUTOMATIC CLASS START FUNCTION
# ---------------------------------

def start_scheduled_class(session_id):

    class_data = get_class_by_id(session_id)

    if not class_data:
        print(f"Session {session_id} not found.")
        return

    if class_data[5] != "Scheduled":
        print(f"Session {session_id} is not scheduled.")
        return

    section = class_data[1]
    class_date = class_data[2]
    start_time = class_data[3]
    end_time = class_data[4]

    print("\n================================")
    print(f"SMARTATTEND: SESSION {session_id}")
    print("Scheduled class is starting!")
    print("Section:", section)
    print("Date:", class_date)
    print("Start:", start_time)
    print("End:", end_time)
    print("================================\n")

    # Calculate scheduled class duration
    from datetime import datetime

    start_datetime = datetime.strptime(
        f"{class_date} {start_time}",
        "%Y-%m-%d %H:%M"
    )

    end_datetime = datetime.strptime(
        f"{class_date} {end_time}",
        "%Y-%m-%d %H:%M"
    )

    planned_duration = (
        end_datetime - start_datetime
    ).total_seconds()

    if planned_duration <= 0:
        print("Invalid class duration.")
        update_class_status(session_id, "Failed")
        return

    update_class_status(session_id, "Running")

    print("Starting classroom attendance camera...")

    try:
        run_attendance_camera(
            session_id,
            section,
            planned_duration
        )

    except Exception as error:
        print("Attendance camera error:", error)
        update_class_status(session_id, "Failed")


# ---------------------------------
# CLASS SCHEDULING
# ---------------------------------

@app.route("/schedule", methods=["GET", "POST"])
def schedule():

    if request.method == "POST":

        section = request.form.get("section")
        class_date = request.form.get("class_date")
        start_time = request.form.get("start_time")
        end_time = request.form.get("end_time")

        if not all([section, class_date, start_time, end_time]):
            return "Please fill in all class details."

        if end_time <= start_time:
            return "End time must be later than start time."

        session_id = save_class(
            section,
            class_date,
            start_time,
            end_time
        )

        scheduled = schedule_class(
            session_id,
            class_date,
            start_time,
            start_scheduled_class
        )

        if scheduled:
            print(f"Session {session_id} successfully registered.")

        return redirect(url_for("schedule"))

    student_list = get_all_students()

    sections = sorted(set(student[2] for student in student_list))

    classes = get_all_classes()

    return render_template(
        "schedule.html",
        sections=sections,
        classes=classes
    )


# ---------------------------------
# DELETE SCHEDULED CLASS
# ---------------------------------

@app.route("/delete-class/<int:session_id>", methods=["POST"])
def delete_scheduled_class(session_id):

    class_data = get_class_by_id(session_id)

    if not class_data:
        return "Class not found."

    if class_data[5] != "Scheduled":
        return "Only scheduled classes can be deleted."

    cancel_class(session_id)
    delete_class(session_id)

    return redirect(url_for("schedule"))


# ---------------------------------
# ATTENDANCE HISTORY
# ---------------------------------

@app.route("/attendance")
def attendance_records():

    records = get_attendance_history()

    return render_template(
        "attendance.html",
        records=records
    )


# ---------------------------------
# DELETE INDIVIDUAL ATTENDANCE RECORD
# ---------------------------------

@app.route("/delete-attendance/<int:record_id>", methods=["POST"])
def delete_attendance_record_route(record_id):

    delete_attendance_record(record_id)

    print(f"Attendance record {record_id} deleted.")

    return redirect(url_for("attendance_records"))


# ---------------------------------
# DELETE ALL ATTENDANCE FOR A CLASS
# ---------------------------------

@app.route("/delete-class-attendance/<int:session_id>", methods=["POST"])
def delete_class_attendance_route(session_id):

    deleted = delete_class_attendance(session_id)

    print(
        f"Deleted {deleted} attendance records "
        f"for session {session_id}."
    )

    return redirect(url_for("attendance_records"))


# ---------------------------------
# DELETE ALL ATTENDANCE HISTORY
# ---------------------------------

@app.route("/delete-all-attendance", methods=["POST"])
def delete_all_attendance_route():

    deleted = delete_all_attendance()

    print(f"Deleted {deleted} attendance records.")

    return redirect(url_for("attendance_records"))


# ---------------------------------
# DELETE COMPLETED CLASS + ITS HISTORY
# ---------------------------------

@app.route("/delete-completed-class/<int:session_id>", methods=["POST"])
def delete_completed_class_route(session_id):

    success = delete_completed_class(session_id)

    if success:
        print(
            f"Completed class {session_id} "
            "and its attendance history deleted."
        )
    else:
        print(
            f"Could not delete class {session_id}. "
            "It may not be completed."
        )

    return redirect(url_for("schedule"))


# ---------------------------------
# START APPLICATION
# ---------------------------------

if __name__ == "__main__":

    start_scheduler()

    # Restore future scheduled classes after restarting the website.
    for class_data in get_all_classes():

        session_id = class_data[0]
        class_date = class_data[2]
        start_time = class_data[3]
        status = class_data[5]

        if status == "Scheduled":

            schedule_class(
                session_id,
                class_date,
                start_time,
                start_scheduled_class
            )

    app.run(
        debug=True,
        use_reloader=False
    )