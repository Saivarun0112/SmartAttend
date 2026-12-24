import sqlite3
import os
from datetime import datetime


DB_PATH = os.path.join("database", "smartattend.db")

os.makedirs("database", exist_ok=True)


# ---------------------------------
# DATABASE CONNECTION
# ---------------------------------

def get_connection():
    return sqlite3.connect(DB_PATH)


# ---------------------------------
# INITIALIZE DATABASE
# ---------------------------------

def initialize_database():

    conn = get_connection()
    cursor = conn.cursor()

    # Students Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            student_id TEXT PRIMARY KEY,
            student_name TEXT NOT NULL,
            section TEXT NOT NULL,
            enrollment_date TEXT NOT NULL
        )
    """)

    # Class Sessions Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS class_sessions (
            session_id INTEGER PRIMARY KEY AUTOINCREMENT,
            section TEXT NOT NULL,
            class_date TEXT NOT NULL,
            start_time TEXT NOT NULL,
            end_time TEXT NOT NULL,
            status TEXT DEFAULT 'Scheduled'
        )
    """)

    # Attendance Records Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance_records (
            record_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            student_id TEXT NOT NULL,
            recognized_seconds REAL DEFAULT 0,
            attendance_percentage REAL DEFAULT 0,
            attendance_status TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES class_sessions(session_id),
            FOREIGN KEY (student_id) REFERENCES students(student_id),
            UNIQUE(session_id, student_id)
        )
    """)

    conn.commit()
    conn.close()


# ---------------------------------
# SAVE STUDENT
# ---------------------------------

def save_student(student_id, student_name, section):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT OR REPLACE INTO students
        (student_id, student_name, section, enrollment_date)
        VALUES (?, ?, ?, ?)
    """, (
        student_id,
        student_name,
        section,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()


# ---------------------------------
# GET ALL STUDENTS
# ---------------------------------

def get_all_students():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT student_id, student_name, section, enrollment_date
        FROM students
        ORDER BY student_id
    """)

    students = cursor.fetchall()
    conn.close()

    return students


# ---------------------------------
# DELETE STUDENT
# ---------------------------------

def delete_student(student_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        DELETE FROM students
        WHERE student_id = ?
    """, (student_id,))

    deleted = cursor.rowcount

    conn.commit()
    conn.close()

    return deleted > 0


# ---------------------------------
# SAVE CLASS
# ---------------------------------

def save_class(section, class_date, start_time, end_time):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO class_sessions
        (section, class_date, start_time, end_time)
        VALUES (?, ?, ?, ?)
    """, (section, class_date, start_time, end_time))

    session_id = cursor.lastrowid

    conn.commit()
    conn.close()

    return session_id


# ---------------------------------
# GET ALL CLASSES
# ---------------------------------

def get_all_classes():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM class_sessions
        ORDER BY class_date DESC, start_time DESC
    """)

    classes = cursor.fetchall()
    conn.close()

    return classes


# ---------------------------------
# GET CLASS BY SESSION ID
# ---------------------------------

def get_class_by_id(session_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM class_sessions
        WHERE session_id = ?
    """, (session_id,))

    result = cursor.fetchone()
    conn.close()

    return result


# ---------------------------------
# UPDATE CLASS STATUS
# ---------------------------------

def update_class_status(session_id, status):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        UPDATE class_sessions
        SET status = ?
        WHERE session_id = ?
    """, (status, session_id))

    conn.commit()
    conn.close()


# ---------------------------------
# DELETE SCHEDULED CLASS
# ---------------------------------

def delete_class(session_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        DELETE FROM class_sessions
        WHERE session_id = ?
        AND status = 'Scheduled'
    """, (session_id,))

    deleted = cursor.rowcount

    conn.commit()
    conn.close()

    return deleted > 0

# ---------------------------------
# GET ATTENDANCE HISTORY
# ---------------------------------

def get_attendance_history():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            ar.record_id,
            ar.session_id,
            cs.section,
            cs.class_date,
            cs.start_time,
            cs.end_time,
            ar.student_id,
            COALESCE(s.student_name, 'Deleted Student'),
            ar.recognized_seconds,
            ar.attendance_percentage,
            ar.attendance_status
        FROM attendance_records ar
        LEFT JOIN class_sessions cs
            ON ar.session_id = cs.session_id
        LEFT JOIN students s
            ON ar.student_id = s.student_id
        ORDER BY cs.class_date DESC, cs.start_time DESC
    """)

    records = cursor.fetchall()
    conn.close()

    return records

# ---------------------------------
# DELETE INDIVIDUAL ATTENDANCE RECORD
# ---------------------------------

def delete_attendance_record(record_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        DELETE FROM attendance_records
        WHERE record_id = ?
    """, (record_id,))

    deleted = cursor.rowcount

    conn.commit()
    conn.close()

    return deleted > 0


# ---------------------------------
# DELETE CLASS ATTENDANCE HISTORY
# ---------------------------------

def delete_class_attendance(session_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        DELETE FROM attendance_records
        WHERE session_id = ?
    """, (session_id,))

    deleted = cursor.rowcount

    conn.commit()
    conn.close()

    return deleted


# ---------------------------------
# DELETE ALL ATTENDANCE HISTORY
# ---------------------------------

def delete_all_attendance():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        DELETE FROM attendance_records
    """)

    deleted = cursor.rowcount

    conn.commit()
    conn.close()

    return deleted


# ---------------------------------
# DELETE COMPLETED CLASS AND HISTORY
# ---------------------------------

def delete_completed_class(session_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT status
        FROM class_sessions
        WHERE session_id = ?
    """, (session_id,))

    result = cursor.fetchone()

    if not result or result[0] != "Completed":
        conn.close()
        return False

    cursor.execute("""
        DELETE FROM attendance_records
        WHERE session_id = ?
    """, (session_id,))

    cursor.execute("""
        DELETE FROM class_sessions
        WHERE session_id = ?
    """, (session_id,))

    conn.commit()
    conn.close()

    return True

def save_attendance_record(
    session_id,
    student_id,
    recognized_seconds,
    attendance_percentage,
    attendance_status
):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT OR REPLACE INTO attendance_records
        (
            session_id,
            student_id,
            recognized_seconds,
            attendance_percentage,
            attendance_status
        )
        VALUES (?, ?, ?, ?, ?)
    """, (
        session_id,
        student_id,
        recognized_seconds,
        attendance_percentage,
        attendance_status
    ))

    conn.commit()
    conn.close()

def get_students_by_section(section):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT student_id, student_name, section
        FROM students
        WHERE section = ?
        ORDER BY student_id
    """, (section,))

    students = cursor.fetchall()
    conn.close()

    return students