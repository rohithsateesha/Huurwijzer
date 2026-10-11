from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """What a tenant sends to POST /chat."""

    message: str = Field(min_length=1)


class ChatResponse(BaseModel):
    """What POST /chat sends back."""

    reply: str


class UploadResponse(BaseModel):
    """What POST /documents sends back after a successful upload."""

    document_id: int
    filename: str
    chunk_count: int


class SearchRequest(BaseModel):
    """What the page sends to POST /search."""

    question: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)  # how many chunks to return (1 to 20)


class SearchResultItem(BaseModel):
    """One matching chunk."""

    filename: str
    chunk_index: int
    content: str
    similarity: float


class SearchResponse(BaseModel):
    """What POST /search sends back: the best matches first."""

    results: list[SearchResultItem]
