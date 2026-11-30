"""Loads demo data on startup (only when the database is empty),
so the app works instantly for a demo."""
import csv
from pathlib import Path

from sqlalchemy.orm import Session

from app import ml_service
from app.models import Assessment, Booking, Hospital, HospitalStat, User, Visit
from app.security import hash_password
from app.services import diet_tips
from ml.features import FICTIONAL_HOSPITALS

ROOT = Path(__file__).resolve().parent.parent
STATS_FILE = ROOT / "data" / "hospital_stats.csv"

HOSPITAL_LOGINS = {
    "Sunrise Care Hospital": "sunrise",
    "Meadow View Hospital": "meadowview",
    "Green Valley Hospital": "greenvalley",
    "Riverside Health Centre": "riverside",
    "Silver Oak Hospital": "silveroak",
    "Blue Lotus Hospital": "bluelotus",
    "Harmony Medical Centre": "harmony",
}
GOV_PASSWORD = "Admin@123"
HOSPITAL_PASSWORD = "Hospital@123"
PATIENT_PASSWORD = "Patient@123"

DEMO_PATIENTS = [
    {"username": "ravi", "full_name": "Ravi Kumar", "district": "Hyderabad", "age": 67, "gender": "Male"},
    {"username": "lakshmi", "full_name": "Lakshmi Devi", "district": "Warangal", "age": 58, "gender": "Female"},
    {"username": "arjun", "full_name": "Arjun Reddy", "district": "Karimnagar", "age": 45, "gender": "Male"},
]


def seed(db: Session) -> bool:
    if db.query(User).first():
        return False  # already seeded

    # 1. Hospitals + their dataset statistics
    hospitals = {}
    for i, h in enumerate(FICTIONAL_HOSPITALS, start=1):
        row = Hospital(name=h["name"], district=h["district"], specialties=h["specialties"],
                       beds=h["beds"], phone=f"040-0000-00{i:02d}")
        db.add(row)
        hospitals[h["name"]] = row
    db.flush()
    with open(STATS_FILE, newline="") as f:
        for r in csv.DictReader(f):
            db.add(HospitalStat(hospital_id=hospitals[r["hospital_name"]].id, diag_group=r["diag_group"],
                                patients=int(r["patients"]), readmitted=int(r["readmitted"])))

    # 2. Logins
    db.add(User(username="admin", password_hash=hash_password(GOV_PASSWORD), role="government",
                full_name="Telangana Health Department"))
    for name, username in HOSPITAL_LOGINS.items():
        db.add(User(username=username, password_hash=hash_password(HOSPITAL_PASSWORD), role="hospital",
                    full_name=f"{name} Admin", hospital_id=hospitals[name].id,
                    district=hospitals[name].district))
    patients = {}
    for p in DEMO_PATIENTS:
        u = User(**p, role="patient", password_hash=hash_password(PATIENT_PASSWORD))
        db.add(u)
        patients[p["username"]] = u
    db.flush()

    # 3. A little history so every page has something to show
    def assess(user, inputs):
        inputs = {"age": user.age, "gender": user.gender, **inputs}
        r = ml_service.predict(inputs)
        a = Assessment(patient_id=user.id, district=user.district, inputs=inputs,
                       probability=r["probability"], risk_level=r["risk_level"], reasons=r["reasons"],
                       diet_tips=diet_tips(inputs.get("diag_group"), inputs.get("a1c_result"),
                                           inputs.get("max_glu_serum"), r["risk_level"]))
        db.add(a)
        db.flush()
        return a

    ravi, lakshmi, arjun = patients["ravi"], patients["lakshmi"], patients["arjun"]
    a1 = assess(ravi, {"diag_group": "Circulatory", "number_inpatient": 3, "number_emergency": 1,
                       "time_in_hospital": 7, "num_medications": 22, "insulin": "Up", "a1c_result": ">8",
                       "diabetes_med": "Yes", "admission_type": "Emergency"})
    b1 = Booking(patient_id=ravi.id, hospital_id=hospitals["Sunrise Care Hospital"].id, assessment_id=a1.id,
                 preferred_date="2026-11-20", reason="Chest discomfort and high sugar", status="Completed")
    db.add(b1)
    db.flush()
    db.add(Visit(booking_id=b1.id, patient_id=ravi.id, hospital_id=b1.hospital_id,
                 diagnosis="Hypertension with uncontrolled type 2 diabetes", diag_group="Circulatory",
                 notes="BP 150/95. Review in 2 weeks.", prescription="Amlodipine 5 mg; continue insulin",
                 diet_tips=diet_tips("Circulatory")))
    a2 = assess(lakshmi, {"diag_group": "Diabetes", "a1c_result": ">7", "number_outpatient": 2})
    db.add(Booking(patient_id=lakshmi.id, hospital_id=hospitals["Riverside Health Centre"].id,
                   assessment_id=a2.id, preferred_date="2026-12-05", reason="Sugar follow-up",
                   status="Requested"))
    assess(arjun, {"diag_group": "Injury", "time_in_hospital": 2})
    db.commit()
    return True
