"""Patient APIs: predict risk, get hospital suggestions, book, see My Records."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app import ml_service
from app.database import get_db
from app.models import Assessment, Booking, Hospital, User, Visit
from app.schemas import AssessmentIn, BookingIn
from app.security import require_role
from app.serializers import assessment_dict, booking_dict, hospital_dict, user_dict, visit_dict
from app.services import diet_tips, recommend_hospitals

router = APIRouter(prefix="/api/patient", tags=["Patient"])
patient_only = require_role("patient")


@router.post("/predict")
def predict(body: AssessmentIn, user: User = Depends(patient_only), db: Session = Depends(get_db)):
    """Enter any report values you have (all optional). Returns the risk level,
    the top 3 reasons, suggested hospitals and diet tips."""
    inputs = body.model_dump(exclude={"district"})
    # Use the profile's age/gender if the patient left them blank in the form
    if inputs.get("age") is None and user.age is not None:
        inputs["age"] = user.age
    if inputs.get("gender") is None and user.gender:
        inputs["gender"] = user.gender
    district = body.district or user.district

    result = ml_service.predict(inputs)
    diag = inputs.get("diag_group") or "Other"
    tips = diet_tips(diag, inputs.get("a1c_result"), inputs.get("max_glu_serum"), result["risk_level"])

    a = Assessment(patient_id=user.id, district=district, inputs=inputs,
                   probability=result["probability"], risk_level=result["risk_level"],
                   reasons=result["reasons"], diet_tips=tips)
    db.add(a)
    db.commit()
    db.refresh(a)
    return {**assessment_dict(a), "percentile": result["percentile"],
            "fields_provided": result["fields_provided"],
            "fields_total": result["fields_total"],
            "recommendation": recommend_hospitals(db, diag, district)}


@router.get("/hospitals")
def hospitals(db: Session = Depends(get_db), user: User = Depends(patient_only)):
    return [hospital_dict(h) for h in db.query(Hospital).order_by(Hospital.name)]


@router.post("/bookings", status_code=201)
def create_booking(body: BookingIn, user: User = Depends(patient_only), db: Session = Depends(get_db)):
    """Book the suggested hospital - or any other hospital the patient prefers."""
    if not db.get(Hospital, body.hospital_id):
        raise HTTPException(404, "Hospital not found")
    if body.assessment_id:
        a = db.get(Assessment, body.assessment_id)
        if not a or a.patient_id != user.id:
            raise HTTPException(404, "Assessment not found")
    b = Booking(patient_id=user.id, hospital_id=body.hospital_id, assessment_id=body.assessment_id,
                preferred_date=body.preferred_date, reason=body.reason, status="Requested")
    db.add(b)
    db.commit()
    db.refresh(b)
    return booking_dict(b)


@router.get("/bookings")
def my_bookings(user: User = Depends(patient_only), db: Session = Depends(get_db)):
    rows = db.query(Booking).filter_by(patient_id=user.id).order_by(Booking.id.desc())
    return [booking_dict(b) for b in rows]


@router.delete("/bookings/{booking_id}")
def cancel_booking(booking_id: int, user: User = Depends(patient_only), db: Session = Depends(get_db)):
    b = db.get(Booking, booking_id)
    if not b or b.patient_id != user.id:
        raise HTTPException(404, "Booking not found")
    if b.status not in ("Requested", "Booked"):
        raise HTTPException(400, f"A {b.status} booking cannot be cancelled")
    b.status = "Cancelled"
    db.commit()
    return booking_dict(b)


@router.get("/records")
def my_records(user: User = Depends(patient_only), db: Session = Depends(get_db)):
    """'My Records': profile, past predictions, bookings, and previous issues (doctor visits)."""
    return {
        "profile": user_dict(user),
        "assessments": [assessment_dict(a) for a in
                        db.query(Assessment).filter_by(patient_id=user.id).order_by(Assessment.id.desc())],
        "bookings": [booking_dict(b) for b in
                     db.query(Booking).filter_by(patient_id=user.id).order_by(Booking.id.desc())],
        "visits": [visit_dict(v) for v in
                   db.query(Visit).filter_by(patient_id=user.id).order_by(Visit.id.desc())],
    }
