"""Hospital APIs: see bookings, accept them, view patient history, record visits."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Assessment, Booking, User, Visit
from app.schemas import VisitIn
from app.security import require_role
from app.serializers import assessment_dict, booking_dict, hospital_dict, user_dict, visit_dict
from app.services import diet_tips

router = APIRouter(prefix="/api/hospital", tags=["Hospital"])
hospital_only = require_role("hospital")


def my_booking(db: Session, user: User, booking_id: int) -> Booking:
    b = db.get(Booking, booking_id)
    if not b or b.hospital_id != user.hospital_id:
        raise HTTPException(404, "Booking not found for your hospital")
    return b


@router.get("/me")
def me(user: User = Depends(hospital_only)):
    if not user.hospital:
        raise HTTPException(400, "This hospital login is not linked to a hospital")
    return {"user": user_dict(user), "hospital": hospital_dict(user.hospital)}


@router.get("/bookings")
def bookings(status: str | None = None, user: User = Depends(hospital_only), db: Session = Depends(get_db)):
    q = db.query(Booking).filter_by(hospital_id=user.hospital_id)
    if status:
        q = q.filter_by(status=status)
    return [booking_dict(b) for b in q.order_by(Booking.id.desc())]


@router.post("/bookings/{booking_id}/accept")
def accept(booking_id: int, user: User = Depends(hospital_only), db: Session = Depends(get_db)):
    b = my_booking(db, user, booking_id)
    if b.status != "Requested":
        raise HTTPException(400, f"Only Requested bookings can be accepted (this one is {b.status})")
    b.status = "Booked"
    db.commit()
    return booking_dict(b)


@router.post("/bookings/{booking_id}/reject")
def reject(booking_id: int, user: User = Depends(hospital_only), db: Session = Depends(get_db)):
    b = my_booking(db, user, booking_id)
    if b.status != "Requested":
        raise HTTPException(400, f"Only Requested bookings can be rejected (this one is {b.status})")
    b.status = "Rejected"
    db.commit()
    return booking_dict(b)


@router.get("/patients/{patient_id}")
def patient_details(patient_id: int, user: User = Depends(hospital_only), db: Session = Depends(get_db)):
    """A hospital can see a patient's reports and history ONLY after it has
    accepted a booking from that patient (privacy rule)."""
    allowed = db.query(Booking).filter(
        Booking.patient_id == patient_id, Booking.hospital_id == user.hospital_id,
        Booking.status.in_(["Booked", "Completed"])).first()
    if not allowed:
        raise HTTPException(403, "Accept this patient's booking before viewing their records")
    patient = db.get(User, patient_id)
    return {
        "profile": user_dict(patient),
        "assessments": [assessment_dict(a) for a in
                        db.query(Assessment).filter_by(patient_id=patient_id).order_by(Assessment.id.desc())],
        "visits": [visit_dict(v) for v in
                   db.query(Visit).filter_by(patient_id=patient_id).order_by(Visit.id.desc())],
    }


@router.post("/bookings/{booking_id}/visit", status_code=201)
def record_visit(booking_id: int, body: VisitIn, user: User = Depends(hospital_only),
                 db: Session = Depends(get_db)):
    """After the consultation: save the diagnosis. It appears in the patient's
    'My Records' as a previous issue, with diet advice for that problem."""
    b = my_booking(db, user, booking_id)
    if b.status != "Booked":
        raise HTTPException(400, "Only an accepted (Booked) appointment can be completed")
    v = Visit(booking_id=b.id, patient_id=b.patient_id, hospital_id=b.hospital_id,
              diagnosis=body.diagnosis, diag_group=body.diag_group, notes=body.notes,
              prescription=body.prescription, diet_tips=diet_tips(body.diag_group))
    b.status = "Completed"
    db.add(v)
    db.commit()
    db.refresh(v)
    return visit_dict(v)
