
from pathlib import Path
import re

from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")

file_path = Path("data/chunks.txt")

raw_text = file_path.read_text(encoding="utf-8")

chunks = re.split(
    r"\n--- Chunk \d+ ---\n",
    raw_text
)

chunks = [chunk.strip() for chunk in chunks if chunk.strip()]

if not chunks:
    raise ValueError("No chunks found. Run Phase 3 first.")

print("Total chunks loaded:", len(chunks))

chunk_embeddings = model.encode(
    chunks,
    convert_to_tensor=True,
    normalize_embeddings=True
)

query = input("\nEnter your question: ")

query_embedding = model.encode(
    query,
    convert_to_tensor=True,
    normalize_embeddings=True
)

similarity_scores = util.cos_sim(
    query_embedding,
    chunk_embeddings
)[0]

top_results = similarity_scores.topk(
    k=min(3, len(chunks))
)

print("\nMost relevant chunks:")

for score, index in zip(
    top_results.values,
    top_results.indices
):

    print("\nSimilarity:", round(score.item(), 4))
    print("Chunk:")
    print(chunks[index.item()])
    print("-" * 50)
