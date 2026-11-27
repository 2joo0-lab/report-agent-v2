"""Query reports through read-only database connections."""

from sqlalchemy import text

from app.core.settings import EMBEDDING_MODEL
from app.db.connection import Database


SNAPSHOT_TABLES = (
    "report_categories",
    "reports",
    "report_embeddings",
    "experiment_reports",
    "daily_work_reports",
    "research_plans",
    "data_processing_reports",
    "prompt_reports",
    "prompt_versions",
    "meeting_minutes",
)
FRESH_EMBEDDING = """
    r.index_status = 'ready'
    AND e.model_name = :model
    AND e.indexed_revision = r.revision
    AND public.vector_dims(e.embedding) = 384
    AND public.vector_norm(e.embedding) > 0
    AND e.overview_hash = encode(sha256(convert_to(r.overview, 'UTF8')), 'hex')
"""
LOOKUP_REPORT = text(f"""
    SELECT r.report_id, c.code AS category_code, r.index_status, r.revision,
           COALESCE(({FRESH_EMBEDDING}), false) AS embedding_fresh
    FROM public.reports AS r
    JOIN public.report_categories AS c ON c.category_id = r.category_id
    LEFT JOIN public.report_embeddings AS e ON e.report_id = r.report_id
    WHERE r.report_id=:rid
""")
SEARCH_JOINS = """
    FROM public.reports AS r
    JOIN public.report_embeddings AS e ON e.report_id = r.report_id
    JOIN public.report_read_view AS v ON v.report_id = r.report_id
"""
COUNT_ELIGIBLE = text(f"SELECT count(*) {SEARCH_JOINS} WHERE {FRESH_EMBEDDING}")
CANDIDATES = text(f"""
    SELECT v.report_id, v.title, v.content, v.overview, v.category_code, v.revision,
           e.embedding OPERATOR(public.<=>) CAST(:vec AS public.vector) AS distance
    {SEARCH_JOINS}
    WHERE {FRESH_EMBEDDING}
      AND (CAST(:cat AS text) IS NULL OR v.category_code=:cat)
      AND (CAST(:rid AS bigint) IS NULL OR v.report_id=:rid)
    ORDER BY distance ASC, v.report_id ASC
    LIMIT :k
""")


class Repository:
    def __init__(self, db: Database) -> None:
        self._db = db

    def candidates(
        self, vector: list[float], category_code: str | None, top_k: int,
        report_id: int | None = None,
    ) -> list[dict]:
        params = {
            "vec": "[" + ",".join(str(float(value)) for value in vector) + "]",
            "model": EMBEDDING_MODEL,
            "cat": category_code,
            "rid": report_id,
            "k": top_k,
        }
        with self._db.read() as connection:
            return [dict(row) for row in connection.execute(CANDIDATES, params).mappings()]

    def lookup(self, report_id: int) -> dict[str, object]:
        params = {"rid": report_id, "model": EMBEDDING_MODEL}
        with self._db.read() as connection:
            row = connection.execute(LOOKUP_REPORT, params).mappings().first()

        if row is None:
            return {"status": "not_found", "report_id": report_id}
        return {"status": "found", **row}

    def preflight(self) -> dict[str, object]:
        with self._db.read() as connection:
            database = connection.exec_driver_sql("SELECT current_database()").scalar_one()
            pgvector = connection.execute(
                text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            ).scalar_one_or_none()
            categories = connection.execute(
                text("SELECT code FROM public.report_categories ORDER BY code")
            ).scalars().all()
            eligible_vectors = (
                connection.execute(COUNT_ELIGIBLE, {"model": EMBEDDING_MODEL}).scalar_one()
                if pgvector else 0
            )
        return {
            "database": database,
            "pgvector": pgvector,
            "categories": list(categories),
            "eligible_vectors": eligible_vectors,
        }

    def snapshot(self) -> dict[str, dict[str, int | str]]:
        snapshot = {}
        with self._db.read() as connection:
            connection.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            for table in SNAPSHOT_TABLES:
                # The table name comes from the fixed list above.
                query = text(f"""
                    SELECT count(*) AS count,
                           encode(sha256(convert_to(
                               COALESCE(string_agg(row_json, chr(10)
                                                   ORDER BY row_json COLLATE "C"), ''),
                               'UTF8'
                           )), 'hex') AS sha256
                    FROM (SELECT row_to_json(t)::text AS row_json
                          FROM public.{table} AS t) AS rows
                """)
                snapshot[table] = dict(connection.execute(query).mappings().one())
        return snapshot
