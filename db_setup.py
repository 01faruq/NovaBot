import chromadb
from config import CHROMA_PATH


def get_chroma_collection(collection_name: str):
    """Returns a persistent ChromaDB collection configured with cosine similarity."""
    # I use PersistentClient instead of an in-memory client so ingested document
    # vectors survive across terminal sessions without re-embedding every run.
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

    # I explicitly set hnsw:space to 'cosine' because cosine distance measures the
    # semantic angle between text embeddings regardless of chunk character length.
    return chroma_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )