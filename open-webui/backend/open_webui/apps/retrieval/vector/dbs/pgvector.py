import os
import uuid
from dotenv import load_dotenv
from typing import Optional, List, Dict, Any
from sqlalchemy import (
    cast,
    column,
    create_engine,
    Column,
    Integer,
    select,
    text,
    Text,
    UUID,
    values,
)
from sqlalchemy.sql import true
from sqlalchemy.pool import NullPool

from sqlalchemy.orm import declarative_base, scoped_session, sessionmaker
from sqlalchemy.dialects.postgresql import JSONB, array
from pgvector.sqlalchemy import Vector
from sqlalchemy.ext.mutable import MutableDict

from open_webui.apps.retrieval.vector.main import VectorItem, SearchResult, GetResult
from open_webui.config import PGVECTOR_DB_URL

VECTOR_LENGTH = 1536
Base = declarative_base()
load_dotenv()


class DocumentChunk(Base):
    __tablename__ = os.environ.get("VECTOR_STORE_NAME")

    file_id = Column(Text, nullable=False)
    text = Column(Text, nullable=False)
    embedding = Column(Vector(dim=VECTOR_LENGTH), nullable=False) 
    fmetadata = Column(JSONB, nullable=False)
    content_id = Column(Text, nullable=False, primary_key=True)


class PgvectorClient:
    def __init__(self) -> None:

        # if no pgvector uri, use the existing database connection
        if not PGVECTOR_DB_URL:
            from open_webui.apps.webui.internal.db import Session

            self.session = Session
        else:
            engine = create_engine(
                PGVECTOR_DB_URL, pool_pre_ping=True, poolclass=NullPool
            )
            SessionLocal = sessionmaker(
                autocommit=False, autoflush=False, bind=engine, expire_on_commit=False
            )
            self.session = scoped_session(SessionLocal)

        try:
            # Ensure the pgvector extension is available
            self.session.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))

            # Create the tables if they do not exist
            # Base.metadata.create_all requires a bind (engine or connection)
            # Get the connection from the session
            connection = self.session.connection()
            Base.metadata.create_all(bind=connection)

            # Create an index on the vector column if it doesn't exist
            """
            self.session.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_langchain_pg_embedding_embedding "
                    "ON langchain_pg_embedding USING ivfflat (embedding vector_cosine_ops);"
                )
            )
            self.session.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_langchain_pg_embedding_collection_id "
                    "ON langchain_pg_embedding (collection_id);"
                )
            )
            self.session.commit()
            print("Initialization complete.")
            """
        except Exception as e:
            self.session.rollback()
            print(f"Error during initialization: {e}")
            raise

    def adjust_vector_length(self, vector: List[float]) -> List[float]:
        # Adjust vector to have length VECTOR_LENGTH
        current_length = len(vector)
        if current_length < VECTOR_LENGTH:
            # Pad the vector with zeros
            vector += [0.0] * (VECTOR_LENGTH - current_length)
        elif current_length > VECTOR_LENGTH:
            raise Exception(
                f"Vector length {current_length} not supported. Max length must be <= {VECTOR_LENGTH}"
            )
        return vector

    def insert(self, collection_name: str, items: List[VectorItem]) -> None:
        print("MASUK INSERT()")
        # print(f"Insert: {items}")
        try:
            new_items = []
            for item in items:
                vector = self.adjust_vector_length(item["embedding"])
                new_chunk = DocumentChunk(
                    file_id=item["file_id"], 
                    text=item["text"], 
                    embedding=vector,
                    fmetadata=item["fmetadata"],
                    content_id=item["content_id"]
                )   
                new_items.append(new_chunk)
            self.session.bulk_save_objects(new_items)
            self.session.commit()
            print(
                f"Inserted {len(new_items)} items into collection '{os.environ.get('VECTOR_STORE_NAME')}'."
            )
        except Exception as e:
            self.session.rollback()
            print(f"Error during insert: {e}")
            raise

    def upsert(self, collection_name: str, items: List[VectorItem]) -> None:
        print("MASUK UPSERT()")
        try:
            for item in items:
                vector = self.adjust_vector_length(item["embedding"])
                existing = (
                    self.session.query(DocumentChunk)
                    .filter(DocumentChunk.file_id == item["file_id"])
                    .first()
                )
                if existing:
                    existing.file_id = item["file_id"]
                    existing.text = item["text"]
                    existing.embedding = vector
                    existing.fmetadata = item["fmetadata"]
                    existing.content_id = item["content_id"]
                else:
                    new_chunk = DocumentChunk(
                        file_id=item["file_id"], 
                        text=item["text"], 
                        embedding=vector,
                        fmetadata=item["fmetadata"],
                        content_id=item["content_id"]
                    )    
                    self.session.add(new_chunk)
            self.session.commit()
            print(f"Upserted {len(items)} items into collection '{os.environ.get('VECTOR_STORE_NAME')}'.")
        except Exception as e:
            self.session.rollback()
            print(f"Error during upsert: {e}")
            raise

    def search(
        self,
        file_id: str,
        vectors: List[List[float]],
        limit: Optional[int] = None,
    ) -> Optional[SearchResult]:
        print("MASUK SEARCH()")
        try:
            if not vectors:
                return None

            # Adjust query vectors to VECTOR_LENGTH
            vectors = [self.adjust_vector_length(vector) for vector in vectors]
            num_queries = len(vectors)

            def vector_expr(vector):
                return cast(array(vector), Vector(VECTOR_LENGTH))

            # Create the values for query vectors
            qid_col = column("qid", Integer)
            q_vector_col = column("q_vector", Vector(VECTOR_LENGTH))
            query_vectors = (
                values(qid_col, q_vector_col)
                .data(
                    [(idx, vector_expr(vector)) for idx, vector in enumerate(vectors)]
                )
                .alias("query_vectors")
            )

            # Build the lateral subquery for each query vector
            subq = (
                select(
                    DocumentChunk.file_id,
                    DocumentChunk.text,
                    (
                        DocumentChunk.embedding.cosine_distance(query_vectors.c.q_vector)
                    ).label("distance"),
                    DocumentChunk.fmetadata,
                    DocumentChunk.content_id
                )
                # .where(DocumentChunk.file_id == file_id)
                .order_by(
                    (DocumentChunk.embedding.cosine_distance(query_vectors.c.q_vector))
                )
            )
            if limit is not None:
                subq = subq.limit(limit)
            subq = subq.lateral("result")

            # Build the main query by joining query_vectors and the lateral subquery
            stmt = (
                select(
                    query_vectors.c.qid,
                    subq.c.file_id,
                    subq.c.text,
                    subq.c.fmetadata,
                    subq.c.content_id,
                    subq.c.distance,
                )
                .select_from(query_vectors)
                .join(subq, true())
                .order_by(query_vectors.c.qid, subq.c.distance)
            )

            result_proxy = self.session.execute(stmt)
            results = result_proxy.all()
            # print(f"Results Search: {results}")

            ids = [[] for _ in range(num_queries)]
            distances = [[] for _ in range(num_queries)]
            documents = [[] for _ in range(num_queries)]
            metadatas = [[] for _ in range(num_queries)]

            if not results:
                return SearchResult(
                    ids=ids,
                    distances=distances,
                    documents=documents,
                    metadatas=metadatas,
                )

            for row in results:
                qid = int(row.qid)
                ids[qid].append(row.file_id)
                distances[qid].append(row.distance)
                documents[qid].append(row.text)
                metadatas[qid].append(row.fmetadata)

            return SearchResult(
                ids=ids, distances=distances, documents=documents, metadatas=metadatas
            )
        except Exception as e:
            print(f"Error during search: {e}")
            return None

    def query(
        self, file_id: str, filter: Dict[str, Any], limit: Optional[int] = None
    ) -> Optional[GetResult]:
        print("MASUK QUERY()")
        try:
            query = self.session.query(DocumentChunk)
            
            for key, value in filter.items():
                query = query.filter(DocumentChunk.fmetadata[key].astext == str(value))
            
            if limit is not None:
                query = query.limit(limit)

            results = query.all()

            if not results:
                return None

            ids = [[result.file_id for result in results]]
            documents = [[result.text for result in results]]
            metadatas = [[result.fmetadata for result in results]]

            return GetResult(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
            )
        except Exception as e:
            print(f"Error during query: {e}")
            return None

    def get(
        self, file_id: str, limit: Optional[int] = None
    ) -> Optional[GetResult]:
        print("MASUK GET()")
        try:
            query = self.session.query(DocumentChunk).filter(
                DocumentChunk.file_id == file_id
            )
            if limit is not None:
                query = query.limit(limit)

            results = query.all()

            if not results:
                return None

            ids = [[result.file_id for result in results]]
            documents = [[result.text for result in results]]
            metadatas = [[result.fmetadata for result in results]]

            return GetResult(ids=ids, documents=documents, metadatas=metadatas)
        except Exception as e:
            print(f"Error during get: {e}")
            return None

    def delete(
        self,
        file_id: str,
        ids: Optional[List[str]] = None,
        filter: Optional[Dict[str, Any]] = None,
    ) -> None:
        print("MASUK DELETE")
        try:
            query = self.session.query(DocumentChunk).filter(
                DocumentChunk.file_id == file_id
            )
            if ids:
                query = query.filter(DocumentChunk.file_id.in_(ids))
            
            deleted = query.delete(synchronize_session=False)
            self.session.commit()
            print(f"Deleted {deleted} items from collection '{os.environ.get('VECTOR_STORE_NAME')}'.")
        except Exception as e:
            self.session.rollback()
            print(f"Error during delete: {e}")
            raise

    def reset(self) -> None:
        try:
            deleted = self.session.query(DocumentChunk).delete()
            self.session.commit()
            print(
                f"Reset complete. Deleted {deleted} items from '{os.environ.get('VECTOR_STORE_NAME')}' table."
            )
        except Exception as e:
            self.session.rollback()
            print(f"Error during reset: {e}")
            raise

    def close(self) -> None:
        pass

    def has_collection(self, file_id: str) -> bool:
        try:
            exists = (
                self.session.query(DocumentChunk)
                .filter(DocumentChunk.file_id == file_id)
                .first()
                is not None
            )
            return exists
        except Exception as e:
            print(f"Error checking collection existence: {e}")
            return False

    def delete_collection(self, file_id: str) -> None:
        self.delete(file_id=file_id)
        print(f"Collection '{file_id}' deleted.")
