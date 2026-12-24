"""One connection helper, pointed at the Postgres from compose.yaml."""

import os
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

DEFAULT_URL = "postgresql://postgres:postgres@127.0.0.1:5433/rag"
SCHEMA = Path(__file__).with_name("schema.sql")


def connect() -> psycopg.Connection:
    connection = psycopg.connect(os.getenv("DATABASE_URL", DEFAULT_URL), autocommit=True)
    connection.execute(SCHEMA.read_text(encoding="utf-8"))
    register_vector(connection)
    return connection
