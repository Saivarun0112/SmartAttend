from apscheduler.schedulers.background import BackgroundScheduler
from datetime import datetime
from zoneinfo import ZoneInfo

# Indian Standard Time
IST = ZoneInfo("Asia/Kolkata")

# Create scheduler
scheduler = BackgroundScheduler(timezone=IST)


def start_scheduler():
    if not scheduler.running:
        scheduler.start()
        print("SmartAttend Scheduler Started!")


def schedule_class(session_id, class_date, start_time, job_function):

    # Convert date and time into datetime
    run_time = datetime.strptime(
        f"{class_date} {start_time}",
        "%Y-%m-%d %H:%M"
    ).replace(tzinfo=IST)

    # Do not schedule past classes
    if run_time <= datetime.now(IST):
        print(f"Session {session_id}: Start time has already passed.")
        return False

    # Schedule the class
    scheduler.add_job(
        func=job_function,
        trigger="date",
        run_date=run_time,
        args=[session_id],
        id=f"class_{session_id}",
        replace_existing=True
    )

    print(f"Session {session_id} scheduled for {run_time}")

    return True


def cancel_class(session_id):

    job_id = f"class_{session_id}"

    if scheduler.get_job(job_id):
        scheduler.remove_job(job_id)
        print(f"Session {session_id} cancelled.")
        return True

    return False