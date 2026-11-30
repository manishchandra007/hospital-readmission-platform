"""Turn database rows into plain dictionaries for JSON responses."""


def iso(dt):
    return dt.isoformat(timespec="seconds") if dt else None


def user_dict(u):
    return {"id": u.id, "username": u.username, "role": u.role, "full_name": u.full_name,
            "district": u.district, "age": u.age, "gender": u.gender, "hospital_id": u.hospital_id,
            "hospital_name": u.hospital.name if u.hospital else None,
            "is_active": u.is_active, "created_at": iso(u.created_at)}


def hospital_dict(h):
    return {"id": h.id, "name": h.name, "district": h.district, "specialties": h.specialties,
            "beds": h.beds, "phone": h.phone}


def assessment_dict(a):
    return {"id": a.id, "district": a.district, "inputs": a.inputs, "probability": a.probability,
            "risk_level": a.risk_level, "reasons": a.reasons, "diet_tips": a.diet_tips,
            "created_at": iso(a.created_at)}


def booking_dict(b):
    return {"id": b.id, "status": b.status, "preferred_date": b.preferred_date, "reason": b.reason,
            "created_at": iso(b.created_at),
            "hospital_id": b.hospital_id, "hospital_name": b.hospital.name if b.hospital else None,
            "hospital_district": b.hospital.district if b.hospital else None,
            "patient_id": b.patient_id,
            "patient_name": b.patient.full_name if b.patient else None,
            "patient_district": b.patient.district if b.patient else None,
            "assessment_id": b.assessment_id,
            "risk_level": b.assessment.risk_level if b.assessment else None}


def visit_dict(v):
    return {"id": v.id, "booking_id": v.booking_id, "diagnosis": v.diagnosis, "diag_group": v.diag_group,
            "notes": v.notes, "prescription": v.prescription, "diet_tips": v.diet_tips,
            "hospital_name": v.hospital.name if v.hospital else None, "visit_date": iso(v.visit_date)}
