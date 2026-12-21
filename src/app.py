
from pathlib import Path

import chromadb
import streamlit as st
from sentence_transformers import SentenceTransformer


# Page configuration


st.set_page_config(
    page_title="RAG PDF Assistant",
    page_icon="📄",
    layout="wide"
)


# Load the embedding model


@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

# Connect to ChromaDB


@st.cache_resource
def load_collection():

    db_path = (
        Path(__file__).resolve().parent.parent
        / "chroma_db"
    )

    client = chromadb.PersistentClient(
        path=str(db_path)
    )

    return client.get_collection(
        name="pdf_document"
    )


# Load application resources

st.title("📄 RAG PDF Assistant")

st.write(
    "Ask questions about your PDF and retrieve "
    "relevant information using semantic search."
)

st.caption(
    "Retrieval-Augmented Generation (RAG) "
    "| Python | Sentence Transformers | ChromaDB"
)

with st.sidebar:
    st.header("About this project")

    st.write(
        """
        This application demonstrates a basic
        Retrieval-Augmented Generation workflow.

        **How it works:**

        1. Extract PDF text.
        2. Split text into chunks.
        3. Generate embeddings.
        4. Retrieve relevant information.
        5. Generate a prompt for ChatGPT.
        """
    )

    st.divider()

    st.subheader("Technology stack")

    st.write(
        """
        - Python
        - Streamlit
        - ChromaDB
        - Sentence Transformers
        - all-MiniLM-L6-v2
        - ChatGPT Free (manual step)
        """
    )


try:
    model = load_model()
    collection = load_collection()

except Exception as error:
    st.error(f"Could not load project resources: {error}")
    st.stop()

# Document information


st.subheader("Document information")

col1, col2, col3 = st.columns(3)

col1.metric("Stored chunks", collection.count())
col2.metric("Embedding dimensions", 384)
col3.metric("Document", "sample.pdf")


st.divider()


# Question input


st.subheader("Ask your PDF")

question = st.text_input(
    "Enter your question:",
    placeholder="What was the company's revenue in 2025?"
)

number_of_chunks = st.slider(
    "Number of relevant chunks",
    min_value=1,
    max_value=5,
    value=3
)


# Retrieve relevant information


if st.button("Search PDF", type="primary"):

    if not question.strip():

        st.warning("Please enter a question.")

    elif collection.count() == 0:

        st.warning("The document database is empty.")

    else:

        try:

            with st.spinner("Searching your document..."):

                question_embedding = model.encode(
                    question,
                    normalize_embeddings=True
                )

                results = collection.query(
                    query_embeddings=[
                        question_embedding.tolist()
                    ],
                    n_results=min(
                        number_of_chunks,
                        collection.count()
                    ),
                    include=[
                        "documents",
                        "metadatas",
                        "distances"
                    ]
                )

            context_parts = []

            st.subheader("Retrieved information")

            for i in range(len(results["ids"][0])):

                document = results["documents"][0][i]

                metadata = results["metadatas"][0][i]

                distance = results["distances"][0][i]

                source = metadata.get(
                    "source",
                    "Unknown"
                )

                chunk_number = metadata.get(
                    "chunk_number",
                    "Unknown"
                )

                context_parts.append(
                    f"Source: {source}\n"
                    f"Chunk: {chunk_number}\n"
                    f"Content:\n{document}"
                )

                with st.expander(
                    f"Result {i + 1} | Distance: {distance:.4f}"
                ):

                    st.write("Source:", source)
                    st.write("Chunk:", chunk_number)
                    st.write(document)

            # Generate ChatGPT prompt

            context = "\n\n".join(context_parts)

            prompt = f"""
You are a helpful document question-answering assistant.

Answer the question using ONLY the information
provided in the context.

If the answer cannot be found in the context,
say that the document does not provide enough information.

Do not invent facts or figures.

Include the relevant page number when available.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

            # Save prompt

            output_path = (
                Path(__file__).resolve().parent.parent
                / "data"
                / "generated_prompt.txt"
            )

            output_path.write_text(
                prompt,
                encoding="utf-8"
            )

            # Display generated prompt

            st.divider()

            st.subheader("Generated ChatGPT prompt")

            st.success(
                "Your prompt has been generated successfully!"
            )

            st.text_area(
                "Copy this prompt into ChatGPT:",
                value=prompt,
                height=350
            )

            st.download_button(
                label="Download generated prompt",
                data=prompt,
                file_name="generated_prompt.txt",
                mime="text/plain"
            )

            st.info(
                "Copy the prompt into ChatGPT Free "
                "to generate your final answer. "
                "Answer generation is currently manual."
            )

        except Exception as error:

            st.error(f"An error occurred: {error}")
