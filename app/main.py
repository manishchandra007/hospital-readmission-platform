"""FastAPI entry point.

Run locally:   uvicorn app.main:app --reload
Then open:     http://127.0.0.1:8000        (website)
               http://127.0.0.1:8000/docs   (interactive API docs / Swagger)
"""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.database import Base, SessionLocal, engine
from app.ml_service import load_model
from app.routers import auth, government, hospital, patient
from app.seed import seed

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(engine)   # create tables if they don't exist
    load_model()                        # load the ML model once, at startup
    with SessionLocal() as db:
        seed(db)                        # demo accounts on first start
    yield


app = FastAPI(
    title="Hospital Readmission Risk & Care Platform",
    description="Predicts 30-day readmission risk and connects patients, hospitals and the "
                "government. Decision support only - not a medical diagnosis.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(auth.router)
app.include_router(patient.router)
app.include_router(hospital.router)
app.include_router(government.router)

# The website (HTML/JS/CSS). Mounted last so /api/... routes win.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
