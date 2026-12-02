"""Sign up, log in, and public info for the forms."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import engine, get_db
from app.ml_service import load_report
from app.models import Hospital, User
from app.schemas import LoginIn, RegisterIn
from app.security import create_token, get_current_user, hash_password, verify_password
from app.serializers import hospital_dict, user_dict
from ml.features import CATEGORY_OPTIONS, FEATURE_LABELS, TELANGANA_DISTRICTS

router = APIRouter(prefix="/api", tags=["Auth & info"])

DISCLAIMER = ("This tool gives decision support only. It is NOT a medical diagnosis. The model was "
              "trained on historical US hospital data (1999-2008) and hospital names are fictional. "
              "Always consult a qualified doctor.")


@router.post("/auth/register", status_code=201)
def register(body: RegisterIn, db: Session = Depends(get_db)):
    """Patients create their own account. Hospital and government accounts are
    created by the government admin."""
    if db.query(User).filter_by(username=body.username).first():
        raise HTTPException(400, "Username already taken")
    user = User(username=body.username, password_hash=hash_password(body.password), role="patient",
                full_name=body.full_name, district=body.district, age=body.age, gender=body.gender)
    db.add(user)
    db.commit()
    db.refresh(user)
    return {"access_token": create_token(user), "token_type": "bearer", "user": user_dict(user)}


@router.post("/auth/login")
def login(body: LoginIn, db: Session = Depends(get_db)):
    user = db.query(User).filter_by(username=body.username).first()
    if not user or not verify_password(body.password, user.password_hash):
        raise HTTPException(401, "Wrong username or password")
    if not user.is_active:
        raise HTTPException(403, "This account has been disabled")
    return {"access_token": create_token(user), "token_type": "bearer", "user": user_dict(user)}


@router.get("/auth/me")
def me(user: User = Depends(get_current_user)):
    return user_dict(user)


@router.get("/meta")
def meta(db: Session = Depends(get_db)):
    """Everything the frontend needs to build its dropdowns."""
    report = load_report()
    return {
        "districts": TELANGANA_DISTRICTS,
        "options": CATEGORY_OPTIONS,
        "labels": FEATURE_LABELS,
        "hospitals": [hospital_dict(h) for h in db.query(Hospital).order_by(Hospital.name)],
        "disclaimer": DISCLAIMER,
        "model": {"name": report["best_model"], "test_roc_auc": report["test_metrics"]["roc_auc"],
                  "trained_at": report["trained_at"],
                  "risk_thresholds": report["risk_thresholds"],
                  "risk_level_actual_rates": report["risk_level_actual_rates"],
                  "score_distribution": report.get("score_distribution")},
    }


@router.get("/health", tags=["Health"])
def health():
    # "database" shows which engine is in use: sqlite (local), mysql (live site) or postgresql
    return {"status": "ok", "database": engine.dialect.name}
