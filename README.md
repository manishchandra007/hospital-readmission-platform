# Hospital Readmission Risk & Care Platform (Telangana)

A full-stack machine-learning project. It predicts whether a diabetic patient is likely to be **readmitted to hospital within 30 days**. It then connects three stakeholders:

| Stakeholder | What they can do |
|---|---|
| **Patient** | Sign up and log in. Enter any report values (all optional) and a district. See a **Low / Medium / High** risk with its **top 3 reasons**. Get the best hospital in the district and the best in the state for similar patients, then book it or any other hospital. Track booking status. Use **My Records** to see past visits, diagnoses, predictions and diet advice. |
| **Hospital** | See all bookings and accept or reject them. **After accepting**, view the patient's reports and history. Record the visit (diagnosis, notes, prescription), which then shows in the patient's records. |
| **Government** | Full CRUD on hospitals and users. A dashboard with KPIs, readmission rate by hospital, a district heatmap, diagnosis-group and demographic breakdowns, hospital load, model fairness metrics, and CSV export. |

> ⚠️ **Disclaimer:** This tool gives decision support only. It is not a medical diagnosis. The model was trained on historical US data (1999–2008), and all hospital names are **fictional**.

---

## Tech stack (and why)

| Part | Tool | Why |
|---|---|---|
| ML | scikit-learn, pandas, Jupyter | Standard, easy to explain |
| Model saving | joblib | Saves the whole Pipeline in one file |
| Backend | FastAPI | Fast, automatic Swagger docs at `/docs` |
| Database | SQLAlchemy, with **SQLite** locally and **MySQL 8** (free cloud MySQL, e.g. Aiven) for the live site | Same code for both; only `DATABASE_URL` changes |
| Login | **bcrypt** + **JWT** + roles | bcrypt keeps passwords safe, JWT proves who you are, and roles decide what you can see |
| Frontend | HTML, Bootstrap 5, JavaScript, Chart.js | No build step; FastAPI serves it |
| Testing | pytest (23 tests) + Postman collection (41 checks) | Covers both the model and the APIs |
| Deployment | Render (`render.yaml`) | Free public `https://…onrender.com` URL straight from GitHub |

---

## Project structure

```
hospital-readmission-platform/
├── ml/
│   ├── readmission_model.ipynb   ← Steps 1–10 with EDA charts (run it to show faculty)
│   ├── train.py                  ← Same steps as a script: python -m ml.train
│   └── features.py               ← Feature list, districts, fictional hospitals (shared with the app)
├── data/
│   ├── diabetic_data.csv         ← Original UCI dataset (#296)
│   ├── IDS_mapping.csv           ← Meaning of the ID columns
│   ├── diabetic_data_with_hospitals.csv.gz  ← Cleaned data + fictional hospital & district on every row
│   └── hospital_stats.csv        ← Per-hospital, per-diagnosis readmission counts
├── models/
│   ├── readmission_pipeline.joblib  ← Trained model (imputer + encoder + Random Forest)
│   ├── model_report.json         ← Metrics, model comparison, thresholds, fairness
│   └── dataset_summary.json      ← Numbers for the government charts
├── app/
│   ├── main.py                   ← FastAPI app (starts everything)
│   ├── database.py  models.py    ← DB connection and tables
│   ├── security.py               ← bcrypt, JWT, role checks
│   ├── ml_service.py             ← Loads the model, predicts, explains top 3 reasons
│   ├── services.py               ← Hospital recommendation + rule-based diet tips
│   ├── seed.py                   ← Demo accounts and data loaded on first start
│   └── routers/                  ← auth.py, patient.py, hospital.py, government.py
├── static/                       ← index, patient, records, hospital, government pages
├── tests/                        ← pytest tests
├── postman/                      ← Postman collection
├── render.yaml                   ← Render deployment (web app; database = cloud MySQL)
└── requirements.txt
```

---

## The ML model (steps 1–10)

1. **Problem:** binary classification, readmitted within 30 days (yes/no).
2. **Data:** UCI *Diabetes 130-US Hospitals 1999–2008* (id 296, CC BY 4.0): 101,766 encounters, 50 columns.
3. **Preprocessing:**
   - `?` becomes missing.
   - Drop `weight` and `payer_code` (mostly empty).
   - Remove encounters that ended in death or hospice.
   - Turn age brackets into numbers.
   - Group ICD-9 codes into 9 diagnosis groups.
   - Result: **99,340 rows, 11.4% readmitted within 30 days.**
4. **EDA:** class balance, rate by age and diagnosis, past inpatient visits, and correlations (charts in the notebook).
5. **Features:** 17 features a patient can read from a discharge report. The 80/20 split is **by patient**, so nobody is in both train and test.
6. **Model selection:** 3-fold grouped cross-validation, all with `class_weight="balanced"`:

   | Model | CV ROC-AUC | Test ROC-AUC | Recall | Precision | F1 |
   |---|---|---|---|---|---|
   | Logistic Regression | 0.636 | 0.642 | 0.51 | 0.17 | 0.25 |
   | Decision Tree | 0.627 | 0.629 | 0.55 | 0.16 | 0.25 |
   | **Random Forest** | **0.644** | **0.648** | 0.54 | 0.17 | 0.26 |

7. **Training:** a sklearn **Pipeline** with these stages:
   - median imputer and scaler for numbers;
   - most-frequent imputer and one-hot encoder for categories;
   - Random Forest.

   **Because the imputers are inside the pipeline, the model predicts even when the patient leaves every field blank.**
8. **Evaluation (tuned model, test set):**
   - ROC-AUC **0.649**, recall **0.55**, F1 0.26.
   - Subgroup metrics by gender, age and race are on the government "ML model" tab.
9. **Tuning:** GridSearchCV picked `n_estimators=250, max_depth=12, min_samples_leaf=50`.
10. **Saving:** `joblib.dump` saves the whole pipeline to `models/readmission_pipeline.joblib`.

**Risk levels:** the bottom, middle and top thirds of model scores. On the test set, the *actual* 30-day readmission rate was **6.5% (Low)**, **9.9% (Medium)** and **17.6% (High)**, so the levels clearly separate patients.

**Top 3 reasons:** for every value the patient entered, the app swaps in a typical value and measures how much the risk changes. The biggest changes are the reasons. This method works with any model.

**Why is AUC only about 0.65?** Readmission is hard to predict from this dataset. Published studies on it report similar AUCs, roughly 0.6–0.7 *(please check the papers you cite)*. Precision is low because only 11% of patients are readmitted. We chose to catch more true readmissions (higher recall) at the cost of more false alarms.

**Our own idea, hospital and location on every row:** the original data has no hospital names. `ml/train.py` assigns every patient to one of **7 fictional Telangana hospitals**, each with a different specialty mix. The app then ranks hospitals by the readmission rate of *similar patients* (same diagnosis group): best in your district, and best in the state.

---

## Run it locally

You need **Python 3.12 or 3.13**.

```bash
cd hospital-readmission-platform
python -m venv venv
# Windows: venv\Scripts\activate      Mac/Linux: source venv/bin/activate
pip install -r requirements.txt

uvicorn app.main:app --reload
```

- Website: http://127.0.0.1:8000
- API docs (Swagger): http://127.0.0.1:8000/docs

A local SQLite file `readmission.db` is created and filled with demo data on first start. Delete it to reset.

**Use MySQL locally instead** (optional): create an empty database, then point `DATABASE_URL` at it before starting:
```powershell
# Windows PowerShell
$env:DATABASE_URL = "mysql://root:YOUR_PASSWORD@127.0.0.1:3306/readmission"
uvicorn app.main:app --reload
```
Tables and demo data are created automatically on first start.

**Re-train the model** (optional, takes about 1 minute):
```bash
python -m ml.train
```

**Open the notebook:**
```bash
pip install -r requirements-notebook.txt
jupyter notebook ml/readmission_model.ipynb
```

**Run the tests:**
```bash
pytest -q
```
To run the same tests on MySQL, set `TEST_DATABASE_URL` to an **empty** MySQL database, e.g. `mysql://root:YOUR_PASSWORD@127.0.0.1:3306/readmission_test`.

## Demo logins

| Role | Username | Password |
|---|---|---|
| Government | `admin` | `Admin@123` |
| Hospital | `sunrise`, `meadowview`, `greenvalley`, `riverside`, `silveroak`, `bluelotus`, `harmony` | `Hospital@123` |
| Patient | `ravi`, `lakshmi`, `arjun` | `Patient@123` |

**Change these passwords before sharing the public URL widely.** The government user can do this from the Users tab, or through the API.

---

## Deploy on Render (public URL)

1. Create a GitHub repository and push this folder:
   ```bash
   git init
   git add .
   git commit -m "Hospital readmission platform"
   git branch -M main
   git remote add origin https://github.com/<your-username>/hospital-readmission-platform.git
   git push -u origin main
   ```
2. **Create a free cloud MySQL database** (Render does not offer MySQL itself). For example on https://aiven.io:
   sign up → **Create service** → **MySQL** → **Free** plan → create. When it is running, copy the
   **Service URI** from the overview page. It looks like
   `mysql://avnadmin:PASSWORD@mysql-xxxx.aivencloud.com:12345/defaultdb?ssl-mode=REQUIRED`.
3. Go to https://render.com and sign in with GitHub.
4. Click **New + → Blueprint**, pick your repository, then click **Apply**. `render.yaml` creates:
   - the **web service** (`pip install -r requirements.txt`, then `uvicorn app.main:app`);
   - a random `SECRET_KEY` for JWT.

   When asked for **`DATABASE_URL`**, paste the MySQL Service URI. Leave `MYSQL_SSL_CA` empty, or paste
   the contents of the provider's **CA certificate** (`ca.pem`) so the server's identity is verified too.
   The connection is always encrypted.
5. Wait for the build to finish. Tables and demo data are created in MySQL automatically on first start.
   Your public URL looks like `https://readmission-platform.onrender.com`. This is step 16, **URL generation**.

**Things to know about the free plans** *(this was my understanding when I wrote it; please check the providers' current pricing pages)*:
- The app **sleeps after about 15 minutes** without visits. The first request after that can take about a minute, so open the site a few minutes before your demo.
- The website and the database both run in the cloud, so **your laptop does not need to be on**.
- Free cloud MySQL plans may be paused after a long period without use; if so, resume it from the provider's dashboard.
- `render.yaml` sets `PYTHON_VERSION=3.13.1`. If Render rejects that version, change it to any Python 3.13.x or 3.12.x that Render lists.

## Test with Postman

1. In Postman, go to **Import** and choose `postman/Readmission_Platform.postman_collection.json`.
2. Open the collection's **Variables** and set `baseUrl`:
   - `http://127.0.0.1:8000` when running locally;
   - your Render URL when deployed.
3. Run the folders **in order**, or use **Run collection**. The login requests save the tokens automatically. All 41 checks passed locally.

---

## Main API endpoints

| Method | Path | Who |
|---|---|---|
| POST | `/api/auth/register`, `/api/auth/login` | anyone |
| GET | `/api/meta`, `/api/health` | anyone |
| POST | `/api/patient/predict` | patient |
| GET/POST/DELETE | `/api/patient/bookings` | patient |
| GET | `/api/patient/records` | patient |
| GET | `/api/hospital/bookings` | hospital |
| POST | `/api/hospital/bookings/{id}/accept` and `/reject` | hospital |
| GET | `/api/hospital/patients/{id}` (only after accepting a booking) | hospital |
| POST | `/api/hospital/bookings/{id}/visit` | hospital |
| GET/POST/PUT/DELETE | `/api/gov/hospitals`, `/api/gov/users` | government |
| GET | `/api/gov/dashboard`, `/api/gov/export/{hospitals\|districts\|bookings}.csv` | government |

Full interactive documentation is at `/docs`.

## Privacy and design choices

- The address is a **district only**, picked from a dropdown of Telangana's 33 districts. There is no street address.
- Passwords are stored only as bcrypt hashes.
- A hospital sees a patient's records only after accepting that patient's booking.
- Race is **not** used as a model input. It is used only to check fairness.
- Diet tips are simple **rules** based on the diagnosis group and sugar levels. They are not ML and not a prescription.

## Dataset credit

Strack, B. et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records.* BioMed Research International. Dataset: UCI Machine Learning Repository, "Diabetes 130-US Hospitals for Years 1999–2008" (id 296), CC BY 4.0.
