"""End-to-end API tests: the full patient -> hospital -> government flow."""
from tests.conftest import login


def test_health_and_website(client):
    assert client.get("/api/health").json() == {"status": "ok"}
    assert "Readmission" in client.get("/").text


def test_meta(client):
    m = client.get("/api/meta").json()
    assert len(m["districts"]) == 33
    assert len(m["hospitals"]) == 7


def test_wrong_password(client):
    r = client.post("/api/auth/login", json={"username": "ravi", "password": "nope"})
    assert r.status_code == 401


def test_register_new_patient(client):
    r = client.post("/api/auth/register", json={"username": "newpatient", "password": "secret123",
                                                "full_name": "New Patient", "district": "Nalgonda"})
    assert r.status_code == 201
    assert r.json()["user"]["role"] == "patient"
    # duplicate username
    r = client.post("/api/auth/register", json={"username": "newpatient", "password": "secret123",
                                                "full_name": "X"})
    assert r.status_code == 400


def test_register_rejects_non_telangana_district(client):
    r = client.post("/api/auth/register", json={"username": "p2", "password": "secret123",
                                                "full_name": "X", "district": "Mumbai"})
    assert r.status_code == 422


def test_password_is_hashed(client):
    from app.database import SessionLocal
    from app.models import User
    with SessionLocal() as db:
        u = db.query(User).filter_by(username="ravi").first()
        assert u.password_hash.startswith("$2") and "Patient@123" not in u.password_hash


def test_no_token_is_rejected(client):
    assert client.post("/api/patient/predict", json={}).status_code == 401


def test_roles_are_enforced(client, patient, hospital):
    assert client.get("/api/gov/dashboard", headers=patient).status_code == 403
    assert client.get("/api/gov/dashboard", headers=hospital).status_code == 403
    assert client.post("/api/patient/predict", json={}, headers=hospital).status_code == 403


def test_predict_empty_form(client, patient):
    r = client.post("/api/patient/predict", json={}, headers=patient)
    assert r.status_code == 200
    body = r.json()
    assert body["risk_level"] in ("Low", "Medium", "High")
    assert body["recommendation"]["best_in_state"] is not None


def test_predict_invalid_value(client, patient):
    r = client.post("/api/patient/predict", json={"insulin": "Maybe"}, headers=patient)
    assert r.status_code == 422


def test_full_booking_flow(client, patient, hospital, gov):
    # 1. Patient predicts risk and gets hospital suggestions for their district
    r = client.post("/api/patient/predict", headers=patient, json={
        "district": "Hyderabad", "diag_group": "Circulatory", "number_inpatient": 3, "insulin": "Up"})
    pred = r.json()
    rec = pred["recommendation"]
    assert rec["best_in_district"]["district"] == "Hyderabad"
    assert len(pred["reasons"]) >= 1 and pred["diet_tips"]

    # 2. Books Sunrise Care Hospital (id of the hospital the 'sunrise' login manages)
    sunrise = client.get("/api/hospital/me", headers=hospital).json()["hospital"]
    b = client.post("/api/patient/bookings", headers=patient, json={
        "hospital_id": sunrise["id"], "assessment_id": pred["id"], "preferred_date": "2026-12-10"}).json()
    assert b["status"] == "Requested"

    # 3. Hospital cannot see records yet for a brand-new patient
    lakshmi = login(client, "lakshmi", "Patient@123")
    lb = client.post("/api/patient/bookings", headers=lakshmi, json={"hospital_id": sunrise["id"]}).json()
    assert client.get(f"/api/hospital/patients/{lb['patient_id']}", headers=hospital).status_code == 403

    # 4. Hospital accepts -> Booked, and can now view the patient
    assert client.post(f"/api/hospital/bookings/{b['id']}/accept", headers=hospital).json()["status"] == "Booked"
    details = client.get(f"/api/hospital/patients/{b['patient_id']}", headers=hospital).json()
    assert len(details["assessments"]) >= 1

    # 5. Hospital records the visit -> Completed, shows in patient's My Records
    v = client.post(f"/api/hospital/bookings/{b['id']}/visit", headers=hospital,
                    json={"diagnosis": "Heart failure follow-up", "diag_group": "Circulatory"})
    assert v.status_code == 201
    records = client.get("/api/patient/records", headers=patient).json()
    assert any(x["diagnosis"] == "Heart failure follow-up" and x["diet_tips"] for x in records["visits"])
    assert any(x["id"] == b["id"] and x["status"] == "Completed" for x in records["bookings"])

    # 6. Another hospital cannot touch this booking
    other = login(client, "harmony", "Hospital@123")
    assert client.post(f"/api/hospital/bookings/{lb['id']}/accept", headers=other).status_code == 404

    # 7. Government sees it on the dashboard
    d = client.get("/api/gov/dashboard", headers=gov).json()
    assert d["kpis"]["bookings"] >= 3


def test_patient_can_cancel(client, patient):
    hid = client.get("/api/patient/hospitals", headers=patient).json()[0]["id"]
    b = client.post("/api/patient/bookings", headers=patient, json={"hospital_id": hid}).json()
    assert client.delete(f"/api/patient/bookings/{b['id']}", headers=patient).json()["status"] == "Cancelled"


def test_government_hospital_crud(client, gov):
    h = client.post("/api/gov/hospitals", headers=gov, json={
        "name": "Test Hospital", "district": "Medak", "beds": 50}).json()
    r = client.put(f"/api/gov/hospitals/{h['id']}", headers=gov, json={
        "name": "Test Hospital 2", "district": "Medak", "beds": 60})
    assert r.json()["beds"] == 60
    assert client.delete(f"/api/gov/hospitals/{h['id']}", headers=gov).status_code == 200
    names = [x["name"] for x in client.get("/api/gov/hospitals", headers=gov).json()]
    assert "Test Hospital 2" not in names


def test_government_user_crud(client, gov):
    u = client.post("/api/gov/users", headers=gov, json={
        "username": "tempuser", "password": "secret123", "role": "patient", "full_name": "Temp"}).json()
    client.put(f"/api/gov/users/{u['id']}", headers=gov, json={"is_active": False})
    r = client.post("/api/auth/login", json={"username": "tempuser", "password": "secret123"})
    assert r.status_code == 403  # disabled
    assert client.delete(f"/api/gov/users/{u['id']}", headers=gov).status_code == 200


def test_hospital_user_needs_hospital(client, gov):
    r = client.post("/api/gov/users", headers=gov, json={
        "username": "nohosp", "password": "secret123", "role": "hospital"})
    assert r.status_code == 400


def test_csv_export(client, gov):
    for name in ["hospitals", "districts", "bookings"]:
        r = client.get(f"/api/gov/export/{name}.csv", headers=gov)
        assert r.status_code == 200 and "text/csv" in r.headers["content-type"]
    assert client.get("/api/gov/export/hospitals.csv", headers=gov).text.startswith("id,name")
