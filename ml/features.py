"""
Shared definitions used by BOTH the training script and the FastAPI app.

Keeping them in one place guarantees that the app sends the model
exactly the same columns, in the same format, that it was trained on.
"""

# ---------------------------------------------------------------------------
# The 17 input features the model uses (all are OPTIONAL for the patient).
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "age",                 # years (dataset gives 10-year brackets -> we use the midpoint)
    "time_in_hospital",    # days in hospital during the last admission (1-14)
    "num_lab_procedures",  # number of lab tests during the stay
    "num_procedures",      # number of non-lab procedures (e.g. scans, surgery)
    "num_medications",     # number of distinct medicines given
    "number_outpatient",   # outpatient visits in the past year
    "number_emergency",    # emergency visits in the past year
    "number_inpatient",    # inpatient (admitted) visits in the past year
    "number_diagnoses",    # number of diagnoses recorded
]

CATEGORICAL_FEATURES = [
    "gender",          # Male / Female
    "admission_type",  # Emergency / Urgent / Elective / Other
    "diag_group",      # main diagnosis group (see DIAG_GROUPS)
    "a1c_result",      # HbA1c test: Not tested / Norm / >7 / >8
    "max_glu_serum",   # glucose serum test: Not tested / Norm / >200 / >300
    "insulin",         # No / Steady / Up / Down
    "diabetes_med",    # Yes / No - on any diabetes medicine
    "med_change",      # Ch / No - diabetes medicine changed during stay
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Friendly labels for the "top 3 reasons" explanation
FEATURE_LABELS = {
    "age": "Age",
    "time_in_hospital": "Days spent in hospital",
    "num_lab_procedures": "Number of lab tests",
    "num_procedures": "Number of procedures",
    "num_medications": "Number of medicines",
    "number_outpatient": "Outpatient visits in the past year",
    "number_emergency": "Emergency visits in the past year",
    "number_inpatient": "Past inpatient admissions in the past year",
    "number_diagnoses": "Number of diagnoses",
    "gender": "Gender",
    "admission_type": "Type of admission",
    "diag_group": "Main diagnosis group",
    "a1c_result": "HbA1c test result",
    "max_glu_serum": "Glucose serum test result",
    "insulin": "Insulin usage",
    "diabetes_med": "On diabetes medicine",
    "med_change": "Diabetes medicine changed",
}

# Allowed values for dropdowns in the patient form
CATEGORY_OPTIONS = {
    "gender": ["Male", "Female"],
    "admission_type": ["Emergency", "Urgent", "Elective", "Other"],
    "diag_group": ["Circulatory", "Respiratory", "Digestive", "Diabetes", "Injury",
                   "Musculoskeletal", "Genitourinary", "Neoplasms", "Other"],
    "a1c_result": ["Not tested", "Norm", ">7", ">8"],
    "max_glu_serum": ["Not tested", "Norm", ">200", ">300"],
    "insulin": ["No", "Steady", "Up", "Down"],
    "diabetes_med": ["Yes", "No"],
    "med_change": ["Ch", "No"],
}

DIAG_GROUPS = CATEGORY_OPTIONS["diag_group"]

# All 33 districts of Telangana (address = district only, never a precise address)
TELANGANA_DISTRICTS = [
    "Adilabad", "Bhadradri Kothagudem", "Hanumakonda", "Hyderabad", "Jagtial",
    "Jangaon", "Jayashankar Bhupalpally", "Jogulamba Gadwal", "Kamareddy",
    "Karimnagar", "Khammam", "Kumuram Bheem Asifabad", "Mahabubabad",
    "Mahabubnagar", "Mancherial", "Medak", "Medchal-Malkajgiri", "Mulugu",
    "Nagarkurnool", "Nalgonda", "Narayanpet", "Nirmal", "Nizamabad",
    "Peddapalli", "Rajanna Sircilla", "Ranga Reddy", "Sangareddy", "Siddipet",
    "Suryapet", "Vikarabad", "Wanaparthy", "Warangal", "Yadadri Bhuvanagiri",
]

# 7 FICTIONAL hospitals. Names are invented on purpose: attaching fake
# readmission numbers to real hospitals could look like an accusation.
# "focus" = diagnosis groups the hospital sees more often (used only to give
# each synthetic hospital a different case mix).
FICTIONAL_HOSPITALS = [
    {"name": "Sunrise Care Hospital", "district": "Hyderabad", "beds": 400,
     "specialties": "Cardiology, General Medicine", "focus": ["Circulatory", "Diabetes"], "weight": 0.24},
    {"name": "Meadow View Hospital", "district": "Hyderabad", "beds": 300,
     "specialties": "Pulmonology, Oncology", "focus": ["Respiratory", "Neoplasms"], "weight": 0.18},
    {"name": "Green Valley Hospital", "district": "Ranga Reddy", "beds": 250,
     "specialties": "Orthopaedics, Trauma", "focus": ["Injury", "Musculoskeletal"], "weight": 0.14},
    {"name": "Riverside Health Centre", "district": "Warangal", "beds": 220,
     "specialties": "Endocrinology, General Medicine", "focus": ["Diabetes", "Digestive"], "weight": 0.13},
    {"name": "Silver Oak Hospital", "district": "Karimnagar", "beds": 180,
     "specialties": "Nephrology, Urology", "focus": ["Genitourinary", "Circulatory"], "weight": 0.11},
    {"name": "Blue Lotus Hospital", "district": "Nizamabad", "beds": 150,
     "specialties": "Gastroenterology", "focus": ["Digestive", "Other"], "weight": 0.10},
    {"name": "Harmony Medical Centre", "district": "Khammam", "beds": 160,
     "specialties": "General Medicine, Pulmonology", "focus": ["Respiratory", "Other"], "weight": 0.10},
]


def icd9_to_group(code) -> str:
    """Group a raw ICD-9 diagnosis code into one of 9 easy-to-explain groups
    (the grouping used in the original paper by Strack et al., 2014)."""
    if code is None:
        return "Other"
    code = str(code).strip()
    if code in ("", "?", "nan"):
        return "Other"
    if code[0] in ("V", "E"):
        return "Other"
    try:
        value = float(code)
    except ValueError:
        return "Other"
    if 390 <= value <= 459 or int(value) == 785:
        return "Circulatory"
    if 460 <= value <= 519 or int(value) == 786:
        return "Respiratory"
    if 520 <= value <= 579 or int(value) == 787:
        return "Digestive"
    if int(value) == 250:
        return "Diabetes"
    if 800 <= value <= 999:
        return "Injury"
    if 710 <= value <= 739:
        return "Musculoskeletal"
    if 580 <= value <= 629 or int(value) == 788:
        return "Genitourinary"
    if 140 <= value <= 239:
        return "Neoplasms"
    return "Other"
