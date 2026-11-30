"""Database connection.

Locally we use a SQLite file (nothing to install).
On Render, the DATABASE_URL environment variable points to a cloud MySQL database
(for example Aiven's free MySQL), and only this one setting changes - the rest of
the code is identical. PostgreSQL URLs still work too.
"""
import os
import ssl
import tempfile
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./readmission.db").strip()
connect_args: dict = {}
engine_args: dict = {"pool_pre_ping": True}

# ---- MySQL (used on Render) -------------------------------------------------
# Cloud providers give URLs like "mysql://user:pass@host:port/db?ssl-mode=REQUIRED".
# We tell SQLAlchemy to use the PyMySQL driver and set up SSL ourselves.
if DATABASE_URL.startswith(("mysql://", "mysql+pymysql://")):
    parts = urlsplit(DATABASE_URL)
    query = [(k, v) for k, v in parse_qsl(parts.query) if k.lower() not in ("ssl-mode", "sslmode", "ssl")]
    query.append(("charset", "utf8mb4"))  # full Unicode (Telugu names, emojis, ...)
    DATABASE_URL = urlunsplit(("mysql+pymysql", parts.netloc, parts.path, urlencode(query), ""))

    if parts.hostname not in ("localhost", "127.0.0.1"):
        # Cloud database: always encrypt the connection.
        # If the provider's CA certificate is pasted into MYSQL_SSL_CA, we also verify the server.
        ca_pem = os.getenv("MYSQL_SSL_CA", "").strip()
        if ca_pem:
            ca_file = os.path.join(tempfile.gettempdir(), "mysql-ca.pem")
            with open(ca_file, "w") as f:
                f.write(ca_pem + "\n")
            ctx = ssl.create_default_context(cafile=ca_file)
        else:
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
        connect_args["ssl"] = ctx
    # Cloud MySQL closes idle connections; recycle them before that happens.
    engine_args["pool_recycle"] = 280

# ---- PostgreSQL (optional) ----------------------------------------------------
for prefix in ("postgres://", "postgresql://"):
    if DATABASE_URL.startswith(prefix):
        DATABASE_URL = "postgresql+psycopg://" + DATABASE_URL[len(prefix):]

# ---- SQLite (local development) ---------------------------------------------
if DATABASE_URL.startswith("sqlite"):
    connect_args["check_same_thread"] = False

engine = create_engine(DATABASE_URL, connect_args=connect_args, **engine_args)
if DATABASE_URL.startswith("sqlite"):
    # SQLite ignores foreign keys unless we switch them on (MySQL/InnoDB always enforces them)
    @event.listens_for(engine, "connect")
    def _fk_on(dbapi_conn, _):
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

SessionLocal = sessionmaker(bind=engine, autoflush=False)


class Base(DeclarativeBase):
    pass


def get_db():
    """FastAPI dependency: opens a DB session per request and always closes it."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
