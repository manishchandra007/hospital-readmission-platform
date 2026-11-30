"""Government (stakeholder) APIs: CRUD on hospitals and users, dashboard analytics, CSV export."""
import csv
import io
from collections import Counter, defaultdict

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.database import get_db
from app.ml_service import load_report, load_summary
from app.models import Assessment, Booking, Hospital, HospitalStat, User
from app.schemas import HospitalIn, UserCreateIn, UserUpdateIn
from app.security import hash_password, require_role
from app.serializers import hospital_dict, user_dict
from ml.features import DIAG_GROUPS, TELANGANA_DISTRICTS

router = APIRouter(prefix="/api/gov", tags=["Government"])
gov_only = require_role("government")


# ----------------------------- Hospitals CRUD ------------------------------
@router.get("/hospitals")
def list_hospitals(db: Session = Depends(get_db), user: User = Depends(gov_only)):
    return [hospital_dict(h) for h in db.query(Hospital).order_by(Hospital.name)]


@router.post("/hospitals", status_code=201)
def create_hospital(body: HospitalIn, db: Session = Depends(get_db), user: User = Depends(gov_only)):
    if db.query(Hospital).filter_by(name=body.name).first():
        raise HTTPException(400, "A hospital with this name already exists")
    h = Hospital(**body.model_dump())
    db.add(h)
    db.commit()
    db.refresh(h)
    return hospital_dict(h)


@router.put("/hospitals/{hospital_id}")
def update_hospital(hospital_id: int, body: HospitalIn, db: Session = Depends(get_db),
                    user: User = Depends(gov_only)):
    h = db.get(Hospital, hospital_id)
    if not h:
        raise HTTPException(404, "Hospital not found")
    for key, value in body.model_dump().items():
        setattr(h, key, value)
    db.commit()
    return hospital_dict(h)


@router.delete("/hospitals/{hospital_id}")
def delete_hospital(hospital_id: int, db: Session = Depends(get_db), user: User = Depends(gov_only)):
    h = db.get(Hospital, hospital_id)
    if not h:
        raise HTTPException(404, "Hospital not found")
    db.query(Booking).filter_by(hospital_id=hospital_id).delete()
    db.query(HospitalStat).filter_by(hospital_id=hospital_id).delete()
    db.query(User).filter_by(hospital_id=hospital_id).update({"hospital_id": None, "is_active": False})
    db.delete(h)
    db.commit()
    return {"deleted": hospital_id}


# ------------------------------- Users CRUD --------------------------------
@router.get("/users")
def list_users(role: str | None = None, db: Session = Depends(get_db), user: User = Depends(gov_only)):
    q = db.query(User)
    if role:
        q = q.filter_by(role=role)
    return [user_dict(u) for u in q.order_by(User.role, User.username)]


@router.post("/users", status_code=201)
def create_user(body: UserCreateIn, db: Session = Depends(get_db), user: User = Depends(gov_only)):
    if db.query(User).filter_by(username=body.username).first():
        raise HTTPException(400, "Username already taken")
    if body.role == "hospital" and not (body.hospital_id and db.get(Hospital, body.hospital_id)):
        raise HTTPException(400, "A hospital login needs a valid hospital_id")
    data = body.model_dump(exclude={"password"})
    u = User(**data, password_hash=hash_password(body.password))
    db.add(u)
    db.commit()
    db.refresh(u)
    return user_dict(u)


@router.put("/users/{user_id}")
def update_user(user_id: int, body: UserUpdateIn, db: Session = Depends(get_db),
                user: User = Depends(gov_only)):
    u = db.get(User, user_id)
    if not u:
        raise HTTPException(404, "User not found")
    data = body.model_dump(exclude_unset=True)
    if "password" in data:
        u.password_hash = hash_password(data.pop("password"))
    for key, value in data.items():
        setattr(u, key, value)
    db.commit()
    return user_dict(u)


@router.delete("/users/{user_id}")
def delete_user(user_id: int, db: Session = Depends(get_db), user: User = Depends(gov_only)):
    u = db.get(User, user_id)
    if not u:
        raise HTTPException(404, "User not found")
    if u.id == user.id:
        raise HTTPException(400, "You cannot delete your own account")
    db.delete(u)
    db.commit()
    return {"deleted": user_id}


# -------------------------------- Dashboard --------------------------------
def hospital_table(db: Session) -> list:
    bookings = db.query(Booking).all()
    rows = []
    for h in db.query(Hospital).order_by(Hospital.name):
        patients = sum(s.patients for s in h.stats)
        readm = sum(s.readmitted for s in h.stats)
        status = Counter(b.status for b in bookings if b.hospital_id == h.id)
        active = status["Requested"] + status["Booked"]
        rows.append({
            "id": h.id, "name": h.name, "district": h.district, "beds": h.beds,
            "dataset_patients": patients, "dataset_readmitted": readm,
            "readmission_rate": round(readm / patients, 4) if patients else None,
            "requested": status["Requested"], "booked": status["Booked"],
            "completed": status["Completed"], "rejected": status["Rejected"],
            "active_bookings": active,
            "load_percent": round(100 * active / h.beds, 1) if h.beds else None,
        })
    return rows


def district_table(db: Session) -> list:
    hosp = defaultdict(lambda: {"hospitals": 0, "patients": 0, "readmitted": 0})
    for h in db.query(Hospital).all():
        d = hosp[h.district]
        d["hospitals"] += 1
        d["patients"] += sum(s.patients for s in h.stats)
        d["readmitted"] += sum(s.readmitted for s in h.stats)
    app = defaultdict(lambda: {"assessments": 0, "high": 0, "prob_sum": 0.0})
    for a in db.query(Assessment).all():
        if a.district:
            d = app[a.district]
            d["assessments"] += 1
            d["high"] += a.risk_level == "High"
            d["prob_sum"] += a.probability
    rows = []
    for name in TELANGANA_DISTRICTS:
        h, a = hosp.get(name), app.get(name)
        rows.append({
            "district": name,
            "hospitals": h["hospitals"] if h else 0,
            "dataset_patients": h["patients"] if h else 0,
            "readmission_rate": round(h["readmitted"] / h["patients"], 4) if h and h["patients"] else None,
            "assessments": a["assessments"] if a else 0,
            "high_risk_share": round(a["high"] / a["assessments"], 4) if a else None,
            "avg_predicted_risk": round(a["prob_sum"] / a["assessments"], 4) if a else None,
        })
    return rows


@router.get("/dashboard")
def dashboard(db: Session = Depends(get_db), user: User = Depends(gov_only)):
    summary, report = load_summary(), load_report()
    assessments = db.query(Assessment).all()
    bookings = db.query(Booking).all()
    stats = db.query(HospitalStat).all()
    diag = []
    for g in DIAG_GROUPS:
        p = sum(s.patients for s in stats if s.diag_group == g)
        r = sum(s.readmitted for s in stats if s.diag_group == g)
        diag.append({"group": g, "patients": p, "rate": round(r / p, 4) if p else None})
    risk_counts = Counter(a.risk_level for a in assessments)
    return {
        "kpis": {
            "patients": db.query(User).filter_by(role="patient").count(),
            "hospitals": db.query(Hospital).count(),
            "assessments": len(assessments),
            "high_risk_assessments": risk_counts["High"],
            "bookings": len(bookings),
            "pending_bookings": sum(b.status == "Requested" for b in bookings),
            "dataset_encounters": summary["total_encounters"],
            "dataset_readmission_rate": summary["overall_rate"],
        },
        "hospitals": hospital_table(db),
        "districts": district_table(db),
        "diag_groups": diag,
        "demographics": {"age": summary["by_age"], "gender": summary["by_gender"], "race": summary["by_race"]},
        "app_risk_levels": {lvl: risk_counts[lvl] for lvl in ["Low", "Medium", "High"]},
        "booking_status": dict(Counter(b.status for b in bookings)),
        "model": {"name": report["best_model"], "test_metrics": report["test_metrics"],
                  "cv_comparison": report["cv_comparison"], "test_comparison": report["test_comparison"],
                  "risk_level_actual_rates": report["risk_level_actual_rates"],
                  "subgroups": report["subgroups"], "best_params": report["best_params"]},
    }


def csv_response(rows: list, filename: str) -> StreamingResponse:
    buf = io.StringIO()
    if rows:
        writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f"attachment; filename={filename}"})


@router.get("/export/{report}.csv")
def export_csv(report: str, db: Session = Depends(get_db), user: User = Depends(gov_only)):
    """report = hospitals | districts | bookings"""
    if report == "hospitals":
        return csv_response(hospital_table(db), "hospitals.csv")
    if report == "districts":
        return csv_response(district_table(db), "districts.csv")
    if report == "bookings":
        rows = [{"id": b.id, "patient_id": b.patient_id, "hospital": b.hospital.name if b.hospital else "",
                 "status": b.status, "preferred_date": b.preferred_date,
                 "risk_level": b.assessment.risk_level if b.assessment else "",
                 "created_at": b.created_at.isoformat(timespec="seconds")} for b in bookings_all(db)]
        return csv_response(rows, "bookings.csv")
    raise HTTPException(404, "Unknown report. Use hospitals, districts or bookings")


def bookings_all(db: Session):
    return db.query(Booking).order_by(Booking.id).all()
