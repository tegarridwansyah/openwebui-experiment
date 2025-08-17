from open_webui.config import VECTOR_DB

if VECTOR_DB == "pgvector":
    from open_webui.apps.retrieval.vector.dbs.pgvector import PgvectorClient

    VECTOR_DB_CLIENT = PgvectorClient()
else:
    raise "pgvector only"