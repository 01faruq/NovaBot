from pathlib import Path
from pypdf import PdfReader
from config import COLLECTION_NAME, CHUNK_SIZE, CHUNK_OVERLAP
from db_setup import get_chroma_collection


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Splits text into overlapping character windows to preserve boundary context."""
    # I normalize whitespace first so awkward PDF line breaks do not waste chunk budget.
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    # I slide the window forward by (chunk_size - overlap) so sentences cut in half
    # at the end of one chunk appear intact at the start of the next chunk.
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(cleaned), step):
        chunk = cleaned[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(cleaned):
            break

    return chunks


def extract_documents(docs_dir: str = "docs"):
    """Reads all .pdf, .md, and .txt files in docs_dir and returns chunked records."""
    ids, documents, metadatas = [], [], []
    folder = Path(docs_dir)

    if not folder.exists():
        raise FileNotFoundError(f"Directory '{docs_dir}' does not exist.")

    # I iterate in sorted filename order so ingestion runs are deterministic.
    for file_path in sorted(folder.iterdir()):
        if not file_path.is_file():
            continue

        suffix = file_path.suffix.lower()
        pages = []  # Stores (page_number, raw_text) tuples

        # I extract PDFs page-by-page rather than as one giant string so I can store
        # accurate page numbers in metadata for inline citations.
        if suffix == ".pdf":
            reader = PdfReader(str(file_path))
            for page_num, page in enumerate(reader.pages, start=1):
                pages.append((page_num, page.extract_text() or ""))
        elif suffix in {".md", ".txt"}:
            pages.append((1, file_path.read_text(encoding="utf-8")))
        else:
            continue

        for page_num, raw_text in pages:
            for idx, chunk in enumerate(chunk_text(raw_text)):
                # I build a deterministic ID from filename, page, and chunk index so
                # re-running ingestion updates existing records instead of duplicating them.
                doc_id = f"{file_path.name}_p{page_num}_c{idx}"
                ids.append(doc_id)
                documents.append(chunk)
                metadatas.append({
                    "source": file_path.name,
                    "page": page_num,
                    "chunk_index": idx,
                })

    return ids, documents, metadatas


def ingest_folder(docs_dir: str = "docs", batch_size: int = 50):
    """Embeds and upserts extracted chunks into ChromaDB in batches."""
    collection = get_chroma_collection(COLLECTION_NAME)
    ids, documents, metadatas = extract_documents(docs_dir)

    if not ids:
        print(f"No supported files (.pdf, .md, .txt) found in '{docs_dir}'.")
        return

    # I upsert in batches to keep memory usage bounded and make ingestion idempotent.
    for i in range(0, len(ids), batch_size):
        collection.upsert(
            ids=ids[i : i + batch_size],
            documents=documents[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size],
        )

    print(f"Ingested {len(ids)} chunks into '{COLLECTION_NAME}' (Total stored: {collection.count()}).")


if __name__ == "__main__":
    ingest_folder("docs")