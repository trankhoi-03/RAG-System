"""Guard for evaluation tooling: refuse to run against any database but the eval one."""
import os

import psycopg2
from dotenv import load_dotenv

load_dotenv()

DEFAULT_EVAL_DB = "rag_eval"
# The production/demo corpus must never be a target for evaluation or ingestion tooling.
PROTECTED_DBS = {"rag_system"}


class EvalDatabaseGuardError(RuntimeError):
    """Raised when the connected database is not the evaluation database."""


def eval_db_name():
    return os.getenv("EVAL_DB_NAME", DEFAULT_EVAL_DB)


def _connection_params(dbname):
    return {
        "dbname": dbname,
        "user": os.getenv("DB_USER", "rag_user"),
        "password": os.getenv("DB_PASSWORD", "rag_password"),
        "host": os.getenv("DB_HOST", "localhost"),
        "port": os.getenv("DB_PORT", "5433"),
    }


def assert_eval_database(conn, expected=None):
    """Abort unless SELECT current_database() equals the expected evaluation database name."""
    expected = expected or eval_db_name()
    if expected in PROTECTED_DBS:
        raise EvalDatabaseGuardError(f"Refusing to run: '{expected}' is a protected database.")
    with conn.cursor() as cur:
        cur.execute("SELECT current_database()")
        actual = cur.fetchone()[0]
    if actual != expected:
        raise EvalDatabaseGuardError(
            f"Refusing to run: connected to '{actual}', expected '{expected}' (EVAL_DB_NAME)."
        )
    return actual


def connect_eval_db():
    """Open a connection to the evaluation database and verify it before returning."""
    name = eval_db_name()
    if name in PROTECTED_DBS:
        raise EvalDatabaseGuardError(f"Refusing to run: '{name}' is a protected database.")
    conn = psycopg2.connect(**_connection_params(name))
    try:
        assert_eval_database(conn, name)
        # End the guard's read transaction so callers can still set autocommit/readonly.
        conn.rollback()
    except Exception:
        conn.close()
        raise
    return conn
