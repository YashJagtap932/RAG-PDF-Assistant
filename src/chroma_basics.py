import chromadb

client = chromadb.PersistentClient(
    path="chroma_db"
)

collection = client.get_or_create_collection(
    name="company_information"
)

collection.upsert(
    ids=["doc1", "doc2", "doc3"],
    documents=[
        "the comapny generated £5 million in revenue,",
        "the organisation employs 250 people.",
        "the company plans to expand internationally."

    ],
    metadatas=[
        {"category": "finance"},
        {"category": "employees"},
        {"category": "strategy"}
    ]
)

print("Total records:", collection.count())

print(collection.get())
