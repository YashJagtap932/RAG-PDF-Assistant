# RAG PDF Assistant

A Python-based PDF question-answering project built using Retrieval-Augmented Generation (RAG) concepts. The application allows users to search PDF documents using natural language and retrieve relevant information through semantic similarity search.

I developed this project to understand how document processing, text embeddings, vector databases and retrieval pipelines work together in an AI-powered application.

## Project Overview

The application takes information from a PDF document and makes it searchable through natural-language questions.

Instead of searching for exact keywords, it uses sentence embeddings to identify document sections that are semantically relevant to the user's question.

The retrieved information is then used to prepare a prompt for ChatGPT, helping generate an answer based on the original document.

## Technologies

- Python
- Streamlit
- ChromaDB
- Sentence Transformers
- LangChain Text Splitters
- PyPDF
- all-MiniLM-L6-v2 embedding model

## How It Works

1. **PDF Text Extraction:** Extracts text and page information from the PDF using PyPDF.
2. **Text Chunking:** Splits extracted text into smaller chunks using LangChain's RecursiveCharacterTextSplitter.
3. **Text Embeddings:** Converts each text chunk into a 384-dimensional vector using Sentence Transformers.
4. **Vector Database:** Stores document chunks, embeddings and metadata in ChromaDB.
5. **Semantic Search:** Converts the user's question into an embedding and retrieves the most relevant document chunks.
6. **Prompt Generation:** Combines the retrieved information and user's question into a context-based prompt.
7. **Answer Generation:** The generated prompt can be copied into ChatGPT Free to produce an answer based on the retrieved document content.

## Application Features

- Extracts text from PDF documents.
- Splits documents into manageable chunks with overlapping context.
- Generates semantic embeddings.
- Stores and retrieves document information using ChromaDB.
- Performs similarity-based searches.
- Displays relevant document chunks through a Streamlit interface.
- Generates prompts containing retrieved document context.
- Supports a manual ChatGPT Free workflow without requiring a paid API.

## Project Structure

```text
RAG-PDF-Assistant/
│
├── data/
│   ├── sample.pdf
│   ├── extracted_text.txt
│   └── chunks.txt
│
├── src/
│   ├── app.py
│   ├── pdf_reader.py
│   ├── text_splitter.py
│   ├── embeddings.py
│   ├── similarity.py
│   ├── search_chunks.py
│   ├── chroma_basics.py
│   ├── vector_store.py
│   ├── retrieve_chunks.py
│   └── rag_pipeline.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Example

Using the included fictional Northstar Retail report, a user can ask:

**Question:** What was the company's revenue in 2025?

The application retrieves the relevant document chunks containing the financial information and prepares a prompt for ChatGPT.

**Retrieved answer:** The company's revenue was £12.4 million in 2025.

## Important Note

This project uses ChatGPT Free through a manual copy-and-paste workflow. The Python application handles document processing, embeddings, retrieval and prompt generation. It does not automatically call the ChatGPT API, and no paid API key is required.

The included Northstar Retail PDF is fictional and is used for learning and demonstration purposes.

## Future Improvements

- Enable direct PDF uploads through the application.
- Support multiple PDF documents.
- Integrate an LLM for automated answer generation.
- Improve page-level citations in generated answers.
- Add conversation history and follow-up questions.

## Author

**Yash Jagtap**

MSc Data Science and Analytics

[GitHub Profile](https://github.com/YashJagtap932)
