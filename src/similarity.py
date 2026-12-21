
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "I love machine learning.",
    "I enjoy studying artificial intelligence.",
    "My car needs new tyres."
]

embeddings = model.encode(
    sentences,
    convert_to_tensor=True,
    normalize_embeddings=True
)

similarity_scores = util.cos_sim(
    embeddings[0],
    embeddings
)

for i, sentence in enumerate(sentences):

    score = similarity_scores[0][i].item()

    print(f"\nSentence: {sentence}")
    print(f"Similarity score: {score:.4f}")
