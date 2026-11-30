"""Database tables (SQLAlchemy ORM).

users            everyone who can log in (role = patient / hospital / government)
hospitals        the 7 fictional Telangana hospitals (government can add/edit/delete)
hospital_stats   per-hospital, per-diagnosis readmission numbers from the dataset
assessments      every risk prediction a patient makes
bookings         appointment requests: Requested -> Booked -> Completed (or Rejected)
visits           what the doctor recorded after seeing the patient
"""
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def now():
    # stored as UTC without timezone info (works the same on SQLite and PostgreSQL)
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Hospital(Base):
    __tablename__ = "hospitals"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120), unique=True)
    district: Mapped[str] = mapped_column(String(60))
    specialties: Mapped[str] = mapped_column(String(255), default="")
    beds: Mapped[int] = mapped_column(Integer, default=100)
    phone: Mapped[str] = mapped_column(String(30), default="")

    stats = relationship("HospitalStat", back_populates="hospital", cascade="all, delete-orphan")


class HospitalStat(Base):
    __tablename__ = "hospital_stats"
    id: Mapped[int] = mapped_column(primary_key=True)
    hospital_id: Mapped[int] = mapped_column(ForeignKey("hospitals.id", ondelete="CASCADE"))
    diag_group: Mapped[str] = mapped_column(String(40))
    patients: Mapped[int] = mapped_column(Integer)
    readmitted: Mapped[int] = mapped_column(Integer)

    hospital = relationship("Hospital", back_populates="stats")


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(50), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(100))
    role: Mapped[str] = mapped_column(String(20))  # patient | hospital | government
    full_name: Mapped[str] = mapped_column(String(100), default="")
    district: Mapped[str | None] = mapped_column(String(60), nullable=True)  # district only, never an address
    age: Mapped[int | None] = mapped_column(Integer, nullable=True)
    gender: Mapped[str | None] = mapped_column(String(10), nullable=True)
    hospital_id: Mapped[int | None] = mapped_column(ForeignKey("hospitals.id", ondelete="SET NULL"),
                                                    nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)

    hospital = relationship("Hospital")


class Assessment(Base):
    __tablename__ = "assessments"
    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    district: Mapped[str | None] = mapped_column(String(60), nullable=True)
    inputs: Mapped[dict] = mapped_column(JSON)  # the report values the patient entered (blank = null)
    probability: Mapped[float] = mapped_column(Float)
    risk_level: Mapped[str] = mapped_column(String(10))
    reasons: Mapped[list] = mapped_column(JSON)
    diet_tips: Mapped[list] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)


class Booking(Base):
    __tablename__ = "bookings"
    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    hospital_id: Mapped[int] = mapped_column(ForeignKey("hospitals.id", ondelete="CASCADE"))
    assessment_id: Mapped[int | None] = mapped_column(ForeignKey("assessments.id", ondelete="SET NULL"),
                                                      nullable=True)
    preferred_date: Mapped[str] = mapped_column(String(20), default="")
    reason: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(20), default="Requested")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)

    patient = relationship("User", foreign_keys=[patient_id])
    hospital = relationship("Hospital")
    assessment = relationship("Assessment")


class Visit(Base):
    __tablename__ = "visits"
    id: Mapped[int] = mapped_column(primary_key=True)
    booking_id: Mapped[int | None] = mapped_column(ForeignKey("bookings.id", ondelete="SET NULL"),
                                                   nullable=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    hospital_id: Mapped[int | None] = mapped_column(ForeignKey("hospitals.id", ondelete="SET NULL"),
                                                    nullable=True)
    diagnosis: Mapped[str] = mapped_column(String(255))
    diag_group: Mapped[str] = mapped_column(String(40), default="Other")
    notes: Mapped[str] = mapped_column(Text, default="")
    prescription: Mapped[str] = mapped_column(Text, default="")
    diet_tips: Mapped[list] = mapped_column(JSON, default=list)
    visit_date: Mapped[datetime] = mapped_column(DateTime, default=now)

    hospital = relationship("Hospital")
