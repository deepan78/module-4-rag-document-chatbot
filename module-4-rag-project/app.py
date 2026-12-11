
import os
import hashlib
from io import BytesIO

import streamlit as st
import chromadb
from pypdf import PdfReader
from dotenv import load_dotenv
from google import genai
from google.genai import types

# --------------------------------
# 1. CONFIGURATION
# --------------------------------

load_dotenv()

st.set_page_config(
    page_title="Chat With Your Documents",
    page_icon="📚",
    layout="wide"
)

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    st.error("Gemini API key not found. Check your .env file.")
    st.stop()

client = genai.Client(api_key=API_KEY)

MODEL_NAME = "gemini-3.8-flash"
EMBEDDING_MODEL = "gemini-embedding-001"

# --------------------------------
# 2. VECTOR DATABASE
# --------------------------------

db = chromadb.PersistentClient(path="./chroma_db")

collection = db.get_or_create_collection(
    name="document_collection",
    metadata={"hnsw:space": "cosine"}
)

# --------------------------------
# 3. TEXT CHUNKING
# --------------------------------

def split_text(text, chunk_size=800, overlap=120):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# --------------------------------
# 4. GENERATE EMBEDDINGS
# --------------------------------

def generate_embeddings(texts, task_type):
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type
        )
    )

    return [item.values for item in response.embeddings]


# --------------------------------
# 5. PROCESS PDF
# --------------------------------

def process_pdf(uploaded_file):
    pdf = PdfReader(BytesIO(uploaded_file.getvalue()))

    chunks = []
    metadatas = []

    for page_number, page in enumerate(pdf.pages, start=1):
        text = page.extract_text() or ""

        page_chunks = split_text(text)

        for chunk in page_chunks:
            chunks.append(chunk)
            metadatas.append({
                "source": uploaded_file.name,
                "page": page_number
            })

    if not chunks:
        raise ValueError(
            "No readable text found in this PDF."
        )

    file_hash = hashlib.sha256(
        uploaded_file.getvalue()
    ).hexdigest()[:12]

    # Remove previous version of this same file
    collection.delete(
        where={"file_hash": file_hash}
    )

    embeddings = []

    for start in range(0, len(chunks), 50):
        batch = chunks[start:start + 50]

        batch_embeddings = generate_embeddings(
            batch,
            "RETRIEVAL_DOCUMENT"
        )

        embeddings.extend(batch_embeddings)

    ids = [
        f"{file_hash}_{i}"
        for i in range(len(chunks))
    ]

    for i, metadata in enumerate(metadatas):
        metadata["file_hash"] = file_hash

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return len(chunks)


# --------------------------------
# 6. RETRIEVE RELEVANT INFORMATION
# --------------------------------

def retrieve_documents(question):
    query_embedding = generate_embeddings(
        [question],
        "RETRIEVAL_QUERY"
    )[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(4, collection.count())
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    return documents, metadatas


# --------------------------------
# 7. GENERATE ANSWER
# --------------------------------

def generate_answer(question, documents, metadatas):

    context_parts = []

    for document, metadata in zip(documents, metadatas):
        context_parts.append(
            f"Source: {metadata['source']}, "
            f"Page: {metadata['page']}\n"
            f"Content: {document}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are a document question-answering assistant.

Answer the user's question using ONLY the
provided document context.

If the answer is not available in the context,
clearly say:
"I could not find this information in
the uploaded documents."

Do not invent information.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

Provide a clear answer and mention the
relevant source file and page number.
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text


# --------------------------------
# 8. STREAMLIT USER INTERFACE
# --------------------------------

st.title("📚 Chat With Your Documents")

st.write(
    "Upload PDF documents and ask questions "
    "based on their content."
)

uploaded_files = st.file_uploader(
    "Upload your PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button("Process Documents", type="primary"):

    if not uploaded_files:
        st.warning("Please upload at least one PDF.")

    else:
        progress = st.progress(0)

        try:
            for index, uploaded_file in enumerate(uploaded_files):
                with st.spinner(
                    f"Processing {uploaded_file.name}..."
                ):
                    count = process_pdf(uploaded_file)

                st.success(
                    f"{uploaded_file.name}: "
                    f"{count} chunks stored."
                )

                progress.progress(
                    (index + 1) / len(uploaded_files)
                )

            st.session_state["documents_processed"] = True

        except Exception as error:
            st.error(f"Processing failed: {error}")

if collection.count() > 0:

    st.divider()
    st.subheader("Ask Questions About Your Documents")

    question = st.text_input(
        "Enter your question:"
    )

    if st.button("Get Answer"):

        if not question.strip():
            st.warning("Please enter a question.")

        else:
            try:
                with st.spinner(
                    "Searching documents and generating answer..."
                ):
                    documents, metadatas = retrieve_documents(
                        question
                    )

                    answer = generate_answer(
                        question,
                        documents,
                        metadatas
                    )

                st.subheader("Answer")
                st.write(answer)

                with st.expander(
                    "View Retrieved Document Sections"
                ):
                    for index, (document, metadata) in enumerate(
                        zip(documents, metadatas), start=1
                    ):
                        st.markdown(
                            f"**Section {index}**"
                        )
                        st.caption(
                            f"File: {metadata['source']} | "
                            f"Page: {metadata['page']}"
                        )
                        st.write(document)
                        st.divider()

            except Exception as error:
                st.error(f"Question answering failed: {error}")

st.divider()

st.caption(
    "Built with Python, Streamlit, Gemini AI and ChromaDB."
)
