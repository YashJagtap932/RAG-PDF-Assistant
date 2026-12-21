
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

input_path = Path("data/extracted_text.txt")

text = input_path.read_text(encoding="utf-8")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    length_function=len
)

chunks = text_splitter.split_text(text)

print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks, start=1):
    print(f"\n--- Chunk {i} ---")
    print(chunk)

output_path = Path("data/chunks.txt")

with output_path.open("w", encoding="utf-8") as file:

    for i, chunk in enumerate(chunks, start=1):

        file.write(f"\n--- Chunk {i} ---\n")
        file.write(chunk)
        file.write("\n")

print("\nChunking completed!")
print("Saved to:", output_path)
