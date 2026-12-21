from pypdf import PdfReader

pdf_path = "data/sample.pdf"

reader = PdfReader(pdf_path)

all_text = ""

print("total Pages: ", len(reader.pages))

for page_number, page in enumerate(reader.pages, start=1):
    text = page.extract_text()
    if text:
        all_text += f"\n\n--- Page {page_number} ---\n"
        all_text += text

output_path = "data/extracted_text.txt"

with open(output_path, "w", encoding="utf-8") as file:
    file.write(all_text)

print("TExt Extraction Completed!")

print("Saved To:", output_path)
