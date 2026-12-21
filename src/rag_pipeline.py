
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

DB_PATH = Path(__file__).resolve().parent.parent / "chroma_db"

client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = client.get_collection(
    name="pdf_document"
)

question = input("\nAsk a question about your PDF: ").strip()

if not question:
    raise ValueError("Please enter a question.")


question_embedding = model.encode(
    question,
    normalize_embeddings=True
)

results = collection.query(
    query_embeddings=[question_embedding.tolist()],
    n_results=min(3, collection.count()),
    include=["documents", "metadatas", "distances"]
)

context_parts = []

for i in range(len(results["ids"][0])):
    document = results["documents"][0][i]
    metadata = results["metadatas"][0][i]

    source = metadata.get("source", "Unknown")
    chunk_number = metadata.get("chunk_number", "Unknown")

    context_parts.append(
        f"Source: {source}\n"
        f"Chunk: {chunk_number}\n"
        f"Content:\n{document}"
    )

context = "\n\n".join(context_parts)

prompt = f"""
You are a helpful document question-answering assistant.

Answer the user's question using ONLY the information
provided in the context below.

If the answer cannot be found in the context,
say that the PDF does not provide enough information.

Do not invent facts or figures.

Include the relevant page number when available.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

output_path = Path("data/generated_prompt.txt")

output_path.write_text(
    prompt,
    encoding="utf-8"
)

print("\n" + "=" * 60)
print("RAG PROMPT GENERATED SUCCESSFULLY")
print("=" * 60)

print("\nYour question:")
print(question)

print("\nRetrieved chunks:", len(context_parts))

print("\nPrompt saved to:", output_path)

print("\n" + "=" * 60)
print("COPY THIS PROMPT INTO CHATGPT")
print("=" * 60)

print(prompt)
