from pydantic import BaseModel
from typing import Optional, List, Any


class VectorItem(BaseModel):
    file_id: str
    text: str
    embedding: List[float]
    fmetadata: Any
    content_id: str

class GetResult(BaseModel):
    ids: Optional[List[List[str]]]
    documents: Optional[List[List[str]]]
    metadatas: Optional[List[List[Any]]]


class SearchResult(GetResult):
    distances: Optional[List[List[float | int]]]
