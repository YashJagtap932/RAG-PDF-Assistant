
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "I love machine learning.",
    "I enjoy studying artificial intelligence.",
    "My car needs new tyres."
]

embeddings = model.encode(sentences)

for sentence, embedding in zip(sentences, embeddings):

    print("\nSentence:", sentence)

    print("Embedding:", embedding)

    print("Number of dimensions:", len(embedding))
