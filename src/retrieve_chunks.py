from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

DB_PATH = Path(__file__).resolve().parent.parent / "chroma_db"

client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

print("Database location:", DB_PATH)
print("Available collections:", client.list_collections())

collection = client.get_collection(
    name="pdf_document"
)

question = input("Ask a question about your PDF: ")

question_embedding = model.encode(
    question,
    normalize_embeddings=True
)

results = collection.query(
    query_embeddings=[question_embedding.tolist()],
    n_results=min(3, collection.count()),
    include=["documents", "metadatas", "distances"]
)

print("\nrelevant information from your PDF:\n")

for i in range(len(results["ids"][0])):
    print("results:", i+1)

    print("Chunk ID:", results["ids"][0][i])

    print("Metadata:", results["metadatas"][0][i])

    print("Distance:", round(results["distances"][0][i], 4))

    print("Document:")
    print(results["documents"][0][i])

    print("-" * 50)
