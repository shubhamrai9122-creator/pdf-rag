from __future__ import annotations

import streamlit as st
from google import genai

from config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_TOP_K,
    EMBEDDING_MODEL_OPTIONS,
)
from src.llm import NOT_FOUND_ANSWER, generate_answer
from src.evaluation import evaluate_retrieval
from src.pdf_loader import PDFLoadError
from src.pipeline import process_pdf_upload
from src.retrieval import retrieve_chunks
from src.vector_db import (
    EmbeddingModelMismatchError,
    chunk_count,
    delete_document,
    document_count,
    get_embedding_model,
    list_documents,
)


st.set_page_config(
    page_title="PDF RAG | Document Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 3rem; }
    [data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        padding: 1rem;
        border-radius: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "chunk_size" not in st.session_state:
    st.session_state.chunk_size = DEFAULT_CHUNK_SIZE
if "chunk_overlap" not in st.session_state:
    st.session_state.chunk_overlap = DEFAULT_CHUNK_OVERLAP
if "top_k" not in st.session_state:
    st.session_state.top_k = DEFAULT_TOP_K
if "similarity_threshold" not in st.session_state:
    st.session_state.similarity_threshold = DEFAULT_SIMILARITY_THRESHOLD
if "use_similarity_threshold" not in st.session_state:
    st.session_state.use_similarity_threshold = True
if "embedding_model" not in st.session_state:
    st.session_state.embedding_model = DEFAULT_EMBEDDING_MODEL
if "gemini_model" not in st.session_state:
    st.session_state.gemini_model = DEFAULT_GEMINI_MODEL
elif st.session_state.gemini_model == "gemini-2.5-flash":
    st.session_state.gemini_model = DEFAULT_GEMINI_MODEL

with st.sidebar:
    st.title("📚 PDF RAG")
    st.caption("Chat with your own documents.")
    page = st.radio(
        "Workspace",
        ["Chat", "Documents", "Evaluation", "Settings"],
        label_visibility="collapsed",
    )
    st.divider()
    document_total = document_count()
    st.metric("Documents in ChromaDB", document_total)
    st.caption(f"{chunk_count():,} chunks indexed")
    st.caption("PDFs and vectors are stored locally.")

if page == "Settings":
    st.title("Settings")
    st.write("Tune how documents are indexed and how questions are answered.")

    left, right = st.columns(2)
    with left:
        st.number_input(
            "Chunk size (characters)",
            min_value=100,
            max_value=5000,
            step=100,
            key="chunk_size",
            help="The maximum text length for each indexed passage.",
        )
        st.number_input(
            "Chunk overlap (characters)",
            min_value=0,
            max_value=2000,
            step=50,
            key="chunk_overlap",
            help="Text repeated between neighboring chunks to preserve context.",
        )
        st.selectbox(
            "Local embedding model",
            options=list(
                dict.fromkeys([DEFAULT_EMBEDDING_MODEL, *EMBEDDING_MODEL_OPTIONS])
            ),
            key="embedding_model",
            help="Changing this requires re-indexing documents.",
        )
    with right:
        st.number_input(
            "Top K retrieved chunks",
            min_value=1,
            max_value=20,
            key="top_k",
            help="Maximum number of passages sent to Gemini.",
        )
        st.checkbox(
            "Use a similarity threshold",
            key="use_similarity_threshold",
        )
        st.slider(
            "Minimum cosine similarity",
            min_value=-1.0,
            max_value=1.0,
            step=0.05,
            key="similarity_threshold",
            disabled=not st.session_state.use_similarity_threshold,
        )
        st.text_input("Gemini model", key="gemini_model")

    stored_embedding_model = get_embedding_model()
    if (
        stored_embedding_model
        and stored_embedding_model != st.session_state.embedding_model
    ):
        st.info(
            "The vector store remembers which embedding model created its vectors. "
            "Use that model for retrieval, or delete the stored documents before "
            "re-indexing with another model."
        )
    st.success("Settings are applied to new uploads and questions.")

elif page == "Evaluation":
    st.title("Retrieval evaluation")
    st.write(
        "Measure whether relevant PDF text appears in the top 3 and top 5 "
        "retrieved chunks."
    )
    st.caption(
        "Enter one question and one distinctive phrase from a relevant PDF "
        "chunk per line. Matching is case-insensitive phrase matching."
    )
    questions_text = st.text_area(
        "Evaluation questions",
        placeholder="What does photosynthesis use?\nHow is glucose produced?",
        key="evaluation_questions",
    )
    relevant_text = st.text_area(
        "Relevant text phrases (same order)",
        placeholder="uses sunlight\nproduced during photosynthesis",
        key="evaluation_relevant_text",
    )

    if st.button(
        "Run evaluation",
        type="primary",
        disabled=document_total == 0,
    ):
        questions = [
            line.strip() for line in questions_text.splitlines() if line.strip()
        ]
        phrases = [
            line.strip() for line in relevant_text.splitlines() if line.strip()
        ]
        st.session_state.evaluation_result = None
        if not questions:
            st.error("Enter at least one evaluation question.")
        elif len(questions) != len(phrases):
            st.error(
                "Enter exactly one relevant text phrase for each question, "
                "in the same order."
            )
        else:
            test_cases = [
                {"question": question, "relevant_text": phrase}
                for question, phrase in zip(questions, phrases)
            ]
            try:
                with st.spinner("Retrieving chunks for each evaluation question..."):
                    st.session_state.evaluation_result = evaluate_retrieval(
                        test_cases,
                        embedding_model=st.session_state.embedding_model,
                    )
            except (
                EmbeddingModelMismatchError,
                ImportError,
                OSError,
                RuntimeError,
                ValueError,
            ) as error:
                st.error(str(error))

    evaluation_result = st.session_state.get("evaluation_result")
    if evaluation_result:
        summary = evaluation_result["summary"]
        hit_3, hit_5, total = st.columns(3)
        hit_3.metric("Hit Rate @3", f"{summary['hit_rate_at_3']:.0%}")
        hit_5.metric("Hit Rate @5", f"{summary['hit_rate_at_5']:.0%}")
        total.metric("Questions", summary["total_questions"])
        st.caption(
            "A hit is 1 when the labeled phrase appears in that question's top K "
            "chunks; the displayed rates are averages across all questions."
        )
        st.subheader("Per-question results")
        st.dataframe(evaluation_result["per_question"], hide_index=True)

elif page == "Documents":
    st.title("Document library")
    st.write("Upload one or more text-based PDFs to index them for retrieval.")

    uploaded_files = st.file_uploader(
        "Choose PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        help="Scanned PDFs need OCR before they can be indexed.",
    )
    if st.button(
        "Process selected PDFs",
        type="primary",
        disabled=not uploaded_files,
    ):
        overall_progress = st.progress(0.0, text="Preparing uploads...")
        for index, uploaded_file in enumerate(uploaded_files):
            with st.status(f"Processing {uploaded_file.name}", expanded=True) as status:
                def report_progress(message: str, progress: float) -> None:
                    status.write(message)
                    overall_progress.progress(
                        (index + progress) / len(uploaded_files),
                        text=f"{uploaded_file.name}: {message}",
                    )

                try:
                    result = process_pdf_upload(
                        uploaded_file.getvalue(),
                        uploaded_file.name,
                        chunk_size=st.session_state.chunk_size,
                        chunk_overlap=st.session_state.chunk_overlap,
                        embedding_model=st.session_state.embedding_model,
                        progress_callback=report_progress,
                    )
                except (
                    EmbeddingModelMismatchError,
                    PDFLoadError,
                    ImportError,
                    OSError,
                    RuntimeError,
                    ValueError,
                ) as error:
                    status.update(label=f"Could not process {uploaded_file.name}", state="error")
                    st.error(str(error))
                else:
                    if result["duplicate"]:
                        status.update(
                            label=f"{uploaded_file.name} is already indexed",
                            state="complete",
                        )
                        st.info(
                            f"Duplicate content found as "
                            f"{result['document_name']}; no work was repeated."
                        )
                    else:
                        status.update(
                            label=f"Indexed {uploaded_file.name}",
                            state="complete",
                        )
                        st.success(
                            f"{result['page_count']} pages, "
                            f"{result['total_characters']:,} extracted characters, "
                            f"{result['chunk_count']} chunks."
                        )
        overall_progress.progress(1.0, text="Upload processing finished.")

    st.subheader("Stored documents")
    documents = list_documents()
    if not documents:
        st.info("No documents have been indexed yet.")
    else:
        for document in documents:
            with st.container(border=True):
                name_column, pages_column, chunks_column, action_column = st.columns(
                    [4, 1, 1, 1]
                )
                name_column.markdown(f"**{document['document_name']}**")
                name_column.caption(f"ID: {document['document_id'][:12]}…")
                pages_column.metric("Pages", document["page_count"])
                chunks_column.metric("Chunks", document["chunk_count"])
                if action_column.button(
                    "Delete",
                    key=f"delete_{document['document_id']}",
                    type="secondary",
                ):
                    delete_document(document["document_id"])
                    st.session_state.chat_history = []
                    st.rerun()

else:
    st.title("Ask your documents")
    st.write(
        "Ask a question and get an answer grounded in the most relevant PDF passages."
    )
    if document_total == 0:
        st.info("Open **Documents** to upload and process a PDF before chatting.")

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("chunks"):
                with st.expander("Inspect retrieved context"):
                    for chunk in message["chunks"]:
                        metadata = chunk["metadata"]
                        st.markdown(
                            f"**{metadata['document_name']} · "
                            f"page {metadata['page']} · "
                            f"similarity {chunk['similarity']:.3f}**"
                        )
                        st.write(chunk["text"])

    question = st.chat_input("Ask a question about your PDFs")
    if question:
        st.session_state.chat_history.append(
            {"role": "user", "content": question}
        )
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and drafting an answer..."):
                threshold = (
                    st.session_state.similarity_threshold
                    if st.session_state.use_similarity_threshold
                    else None
                )
                try:
                    chunks = retrieve_chunks(
                        question,
                        top_k=st.session_state.top_k,
                        embedding_model=st.session_state.embedding_model,
                        similarity_threshold=threshold,
                    )
                    result = generate_answer(
                        question,
                        chunks,
                        model_name=st.session_state.gemini_model,
                    )
                except (
                    EmbeddingModelMismatchError,
                    ImportError,
                    OSError,
                    RuntimeError,
                    ValueError,
                    genai.errors.APIError,
                ) as error:
                    st.error(str(error))
                else:
                    answer = result["answer"]
                    if result["sources"]:
                        source_labels = [
                            f"{source['document_name']} (page {source['page']})"
                            for source in result["sources"]
                        ]
                        answer += "\n\n**Sources:** " + "; ".join(source_labels)
                    elif not chunks:
                        answer = NOT_FOUND_ANSWER
                    st.markdown(answer)
                    if chunks:
                        with st.expander("Inspect retrieved context"):
                            for chunk in chunks:
                                metadata = chunk["metadata"]
                                st.markdown(
                                    f"**{metadata['document_name']} · "
                                    f"page {metadata['page']} · "
                                    f"similarity {chunk['similarity']:.3f}**"
                                )
                                st.write(chunk["text"])
                    st.session_state.chat_history.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "chunks": chunks,
                        }
                    )
