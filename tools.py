import json
from config import COLLECTION_NAME, MAX_COSINE_DISTANCE
from db_setup import get_chroma_collection

# I define the tool schema using the flat OpenAI Responses API structure
# (top-level 'name', 'description', and 'parameters') with strict property validation.
TOOL_SCHEMAS = [
    {
        "type": "function",
        "name": "search_company_docs",
        "description": "Search NovaPay internal handbooks and policy documents for HR, leave, stipends, remote work, and security rules.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Specific search query describing the company policy or fact needed.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    }
]


def search_company_docs(query: str, top_k: int = 3) -> str:
    """Queries ChromaDB and returns relevant chunks that pass the cosine distance cutoff."""
    collection = get_chroma_collection(COLLECTION_NAME)

    # I guard against querying an empty database if someone runs main.py before ingest.py.
    if collection.count() == 0:
        return json.dumps({
            "status": "empty_database",
            "message": "Knowledge base is empty. Run ingest.py first.",
            "matches": [],
        })

    results = collection.query(query_texts=[query], n_results=top_k)

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    # I filter out chunks whose cosine distance exceeds MAX_COSINE_DISTANCE because
    # vector search always returns top_k items even when the query is totally off-topic.
    matches = []
    for doc, meta, dist in zip(docs, metas, distances):
        if dist <= MAX_COSINE_DISTANCE:
            matches.append({
                "source": meta.get("source", "unknown"),
                "page": meta.get("page", 1),
                "cosine_distance": round(dist, 4),
                "content": doc,
            })

    if not matches:
        return json.dumps({"status": "no_relevant_matches", "matches": []})

    return json.dumps({"status": "success", "matches": matches})


# I map tool names to Python callables in a registry dictionary so the agent loop
# can dispatch calls safely without using unsafe dynamic evaluation like eval().
AVAILABLE_TOOLS = {
    "search_company_docs": search_company_docs,
}