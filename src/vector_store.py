from pathlib import Path
import re
import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
input_path = Path("data/chunks.txt")
raw_text = input_path.read_text(encoding="utf-8")

chunks = re.split(
    r"\n--- Chunk \d+ ---\n",
    raw_text
)
chunks = [
    chunk.strip()
    for chunk in chunks
    if chunk.strip()
]
if not chunks:
    raise ValueError("No chunks found. Run phase 3 first")

print("Chunks Loaded:", len(chunks))

embeddings = model.encode(
    chunks,
    normalize_embeddings=True
)

DB_PATH = Path(__file__).resolve().parent.parent / "chroma_db"

client = chromadb.PersistentClient(
    path=str(DB_PATH)

)
print("Database location:", DB_PATH)

collection = client.get_or_create_collection(
    name="pdf_document",
    metadata={"hnsw:space": "cosine"}

)
print("Collection name:", collection.name)
ids = [
    f"chunk_{i}"
    for i in range(len(chunks))
]

metadatas = [
    {
        "source": "sample.pdf",
        "chunk_number": i
    }
    for i in range(len(chunks))
]

collection.upsert(
    ids=ids,
    documents=chunks,
    embeddings=embeddings.tolist(),
    metadatas=metadatas
)

print("\nDatabase successfully updated!")
print("Total records:", collection.count())

print("\nStored IDs:")
print(collection.get()["ids"])
