
import os
import sys
import pytest
from pathlib import Path



def login(client, username, password):
    r = client.post(
        "/api/auth/login",
        json={
            "username": username,
            "password": password
        }
    )

    assert r.status_code == 200, r.text

    return {
        "Authorization": "Bearer " + r.json()["access_token"]
    }

# Create a separate database for testing
TEST_DB = Path(__file__).resolve().parent / "test.db"

# Remove an old test database if it exists
if TEST_DB.exists():
    TEST_DB.unlink()

# Force the application to use the test database.
# Set TEST_DATABASE_URL (e.g. mysql://root@127.0.0.1:3306/readmission_test, an EMPTY database)
# to run the same tests against MySQL instead of SQLite.
os.environ["DATABASE_URL"] = os.getenv("TEST_DATABASE_URL", f"sqlite:///{TEST_DB.as_posix()}")

# Add project root to Python path
sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent)
)

from fastapi.testclient import TestClient
from app.main import app


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def patient(client):
    return login(client, "ravi", "Patient@123")


@pytest.fixture(scope="session")
def hospital(client):
    return login(client, "sunrise", "Hospital@123")


@pytest.fixture(scope="session")
def gov(client):
    return login(client, "admin", "Admin@123")
