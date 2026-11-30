"""Request bodies (Pydantic). FastAPI validates every request against these."""
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from ml.features import TELANGANA_DISTRICTS

Role = Literal["patient", "hospital", "government"]


def check_district(value):
    if value in (None, ""):
        return None
    if value not in TELANGANA_DISTRICTS:
        raise ValueError("District must be one of the Telangana districts")
    return value


class LoginIn(BaseModel):
    username: str
    password: str


class RegisterIn(BaseModel):
    username: str = Field(min_length=3, max_length=50)
    password: str = Field(min_length=6, max_length=72)
    full_name: str = Field(min_length=1, max_length=100)
    district: Optional[str] = None
    age: Optional[int] = Field(None, ge=0, le=120)
    gender: Optional[Literal["Male", "Female"]] = None

    _district = field_validator("district")(check_district)


class AssessmentIn(BaseModel):
    """Every field is OPTIONAL. Leave anything blank and the model fills it in."""
    district: Optional[str] = None
    age: Optional[float] = Field(None, ge=0, le=120)
    gender: Optional[Literal["Male", "Female"]] = None
    time_in_hospital: Optional[float] = Field(None, ge=0, le=60)
    num_lab_procedures: Optional[float] = Field(None, ge=0, le=200)
    num_procedures: Optional[float] = Field(None, ge=0, le=20)
    num_medications: Optional[float] = Field(None, ge=0, le=100)
    number_outpatient: Optional[float] = Field(None, ge=0, le=50)
    number_emergency: Optional[float] = Field(None, ge=0, le=50)
    number_inpatient: Optional[float] = Field(None, ge=0, le=30)
    number_diagnoses: Optional[float] = Field(None, ge=0, le=20)
    admission_type: Optional[Literal["Emergency", "Urgent", "Elective", "Other"]] = None
    diag_group: Optional[Literal["Circulatory", "Respiratory", "Digestive", "Diabetes", "Injury",
                                 "Musculoskeletal", "Genitourinary", "Neoplasms", "Other"]] = None
    a1c_result: Optional[Literal["Not tested", "Norm", ">7", ">8"]] = None
    max_glu_serum: Optional[Literal["Not tested", "Norm", ">200", ">300"]] = None
    insulin: Optional[Literal["No", "Steady", "Up", "Down"]] = None
    diabetes_med: Optional[Literal["Yes", "No"]] = None
    med_change: Optional[Literal["Ch", "No"]] = None

    _district = field_validator("district")(check_district)


class BookingIn(BaseModel):
    hospital_id: int
    assessment_id: Optional[int] = None
    preferred_date: str = ""
    reason: str = ""


class VisitIn(BaseModel):
    diagnosis: str = Field(min_length=2, max_length=255)
    diag_group: Literal["Circulatory", "Respiratory", "Digestive", "Diabetes", "Injury",
                        "Musculoskeletal", "Genitourinary", "Neoplasms", "Other"] = "Other"
    notes: str = ""
    prescription: str = ""


class HospitalIn(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    district: str
    specialties: str = ""
    beds: int = Field(100, ge=1, le=5000)
    phone: str = ""

    _district = field_validator("district")(check_district)


class UserCreateIn(BaseModel):
    username: str = Field(min_length=3, max_length=50)
    password: str = Field(min_length=6, max_length=72)
    role: Role
    full_name: str = ""
    district: Optional[str] = None
    age: Optional[int] = Field(None, ge=0, le=120)
    gender: Optional[Literal["Male", "Female"]] = None
    hospital_id: Optional[int] = None

    _district = field_validator("district")(check_district)


class UserUpdateIn(BaseModel):
    full_name: Optional[str] = None
    district: Optional[str] = None
    is_active: Optional[bool] = None
    password: Optional[str] = Field(None, min_length=6, max_length=72)
    hospital_id: Optional[int] = None

    _district = field_validator("district")(check_district)
