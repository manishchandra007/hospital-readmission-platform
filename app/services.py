"""Business rules that are not machine learning:
- hospital recommendation (which hospital treated similar patients best)
- rule-based diet advice
"""
from sqlalchemy.orm import Session

from app.models import Hospital

MIN_PATIENTS = 30  # ignore a hospital's rate if it saw fewer similar patients than this


def hospital_scores(db: Session, diag_group: str) -> list:
    """For every hospital: how many patients with this diagnosis group it treated
    and what share of them came back within 30 days (lower = better)."""
    result = []
    for h in db.query(Hospital).all():
        similar = [s for s in h.stats if s.diag_group == diag_group]
        patients = sum(s.patients for s in similar)
        readmitted = sum(s.readmitted for s in similar)
        total = sum(s.patients for s in h.stats)
        total_readm = sum(s.readmitted for s in h.stats)
        result.append({
            "id": h.id, "name": h.name, "district": h.district, "specialties": h.specialties,
            "beds": h.beds, "phone": h.phone,
            "similar_patients": patients,
            "similar_readmission_rate": round(readmitted / patients, 4) if patients else None,
            "overall_readmission_rate": round(total_readm / total, 4) if total else None,
        })
    return result


def recommend_hospitals(db: Session, diag_group: str, district: str | None) -> dict:
    scores = hospital_scores(db, diag_group)
    eligible = [h for h in scores if h["similar_patients"] >= MIN_PATIENTS]
    eligible.sort(key=lambda h: (h["similar_readmission_rate"], -h["similar_patients"]))
    in_district = [h for h in eligible if district and h["district"] == district]
    return {
        "diag_group": diag_group,
        "district": district,
        "best_in_district": in_district[0] if in_district else None,
        "best_in_state": eligible[0] if eligible else None,
        "all_hospitals": sorted(scores, key=lambda h: h["name"]),
        "note": None if in_district else
        f"No partner hospital in {district or 'your district'} has treated enough similar patients, "
        "so the best hospital in the state is shown.",
    }


DIET_BY_GROUP = {
    "Circulatory": ["Cut down salt: avoid pickles, papad and packaged snacks.",
                    "Use less oil and ghee; prefer steamed, boiled or grilled food.",
                    "Eat oats, dal, green leafy vegetables and fruits like guava and papaya."],
    "Respiratory": ["Drink warm fluids and plenty of water.",
                    "Eat vitamin C foods such as amla, oranges and guava.",
                    "Avoid very cold drinks and deep-fried food."],
    "Digestive": ["Eat small, frequent meals and chew well.",
                  "Prefer curd, buttermilk, idli and khichdi; avoid very spicy food.",
                  "Limit tea, coffee and alcohol."],
    "Diabetes": ["Choose millets (jowar, ragi), brown rice or chapati over white rice.",
                 "Avoid sweets, sugary drinks and fruit juices; eat whole fruit in small portions.",
                 "Fill half the plate with vegetables and include protein (dal, eggs, fish)."],
    "Injury": ["Eat protein-rich food (dal, eggs, paneer, fish) to help healing.",
               "Include milk, curd and ragi for calcium.",
               "Drink enough water and eat fruits for vitamin C."],
    "Musculoskeletal": ["Include calcium foods: milk, curd, ragi, sesame (til).",
                        "Get vitamin D from morning sunlight and eggs or fish.",
                        "Keep a healthy weight to reduce joint strain."],
    "Genitourinary": ["Drink enough water unless the doctor has limited fluids.",
                      "Reduce salt and processed food.",
                      "Ask the doctor before taking high-protein or potassium supplements."],
    "Neoplasms": ["Eat small nutritious meals often, with protein at every meal.",
                  "Choose fresh, well-cooked food and wash fruits and vegetables well.",
                  "Follow your oncology team's specific diet advice."],
    "Other": ["Eat a balanced plate: vegetables, whole grains and protein.",
              "Drink enough water and limit sugar, salt and fried food.",
              "Walk for 30 minutes a day if your doctor allows it."],
}


def diet_tips(diag_group: str | None, a1c: str | None = None, glucose: str | None = None,
              risk: str | None = None) -> list:
    tips = list(DIET_BY_GROUP.get(diag_group or "Other", DIET_BY_GROUP["Other"]))
    if a1c in (">7", ">8") or glucose in (">200", ">300"):
        tips.append("Your sugar levels look high: avoid sweets and white rice, and check sugar regularly.")
    if risk == "High":
        tips.append("Your readmission risk is high: follow your medicine schedule and attend follow-up visits.")
    tips.append("These are general tips, not a medical prescription. Follow your doctor's advice.")
    return tips
