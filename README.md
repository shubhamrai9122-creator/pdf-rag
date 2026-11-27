# PDF_RAG

A modular PDF question-answering application built with Python 3.11+, PyMuPDF,
LangChain text splitters, local Sentence Transformers embeddings, persistent
ChromaDB storage, Gemini, and Streamlit.

## What is RAG?

Retrieval-Augmented Generation (RAG) combines document search with a language
model. Instead of asking the model to answer from memory alone, the application
first finds passages in your PDFs that relate to your question. Gemini receives
those passages and uses them as the evidence for its answer.

This makes answers easier to trace to your material. It does not guarantee that
every answer is correct, so check the cited PDF pages for important decisions.

## Project architecture

```text
PDF_RAG/
├── data/
│   └── uploads/              # Original uploaded PDFs (local, ignored by Git)
├── vectorstore/               # Persistent ChromaDB files (local, ignored by Git)
├── src/
│   ├── pdf_loader.py          # Extract per-page text and metadata with PyMuPDF
│   ├── chunking.py            # Split pages and assign stable chunk IDs
│   ├── embeddings.py          # Generate local Sentence Transformers vectors
│   ├── vector_db.py           # Store, list, and delete document vectors
│   ├── retrieval.py           # Embed questions and search ChromaDB
│   ├── llm.py                 # Ask Gemini using retrieved evidence
│   └── pipeline.py            # Coordinate uploads and skip duplicates
├── app.py                     # Streamlit dashboard, document library, and chat
├── config.py                  # Paths and defaults
├── requirements.txt
├── .env.example
└── README.md
```

## How the RAG pipeline works

```text
PDF upload
  → PyMuPDF extracts text page by page
  → RecursiveCharacterTextSplitter creates page-aware chunks
  → Sentence Transformers generates embeddings locally
  → ChromaDB persists chunk text, vectors, and metadata
  → The question is embedded using the same model
  → ChromaDB returns the most similar chunks
  → Gemini answers using only those chunks
  → The UI shows the actual source document names and PDF pages
```

### PDF text extraction

`src/pdf_loader.py` reads each page with PyMuPDF and keeps its one-based page
number, document name, document ID, and total page count. Empty pages are
preserved for page counting but do not produce chunks. A PDF with no selectable
text is treated as scanned and needs OCR before upload. Corrupted and
password-protected PDFs produce actionable errors.

### Chunking and overlap

`src/chunking.py` uses LangChain's `RecursiveCharacterTextSplitter`. The default
chunk size is **1,000 characters**, and the default overlap is **200 characters**.
The splitter tries paragraph, newline, and space boundaries before splitting
smaller pieces. Each page is split separately so a chunk always retains its
original page number.

Chunk size controls how much text is sent to search and Gemini for each passage.
Smaller chunks can make retrieval more precise; larger chunks retain more
surrounding detail. Overlap repeats a small amount of text between neighboring
chunks, helping preserve meaning when a sentence or idea crosses a boundary.
Very large overlap creates redundant vectors and uses more storage.

Change chunk size and overlap in the app's **Settings** page. These values apply
to future uploads; re-upload a document after changing them if you want it
re-indexed.

### Embeddings and Sentence Transformers

An embedding is a list of numbers representing the meaning of a piece of text.
Sentence Transformers runs the configured model locally and converts both
document chunks and questions into vectors. Similar meanings tend to have
nearby vectors. Embeddings do not use the Gemini API or require a paid embedding
service.

The default model is
`sentence-transformers/all-MiniLM-L6-v2`. It is downloaded automatically the
first time it is needed and then cached by Sentence Transformers. The model can
be selected in **Settings**. A vector index can only be searched with the same
embedding model used to create its vectors. The app detects mismatches and asks
you to use the original model or delete and re-index documents.

### ChromaDB and semantic search

ChromaDB stores each chunk's unique ID, original text, embedding vector, PDF
document ID, file name, page number, and related metadata. Its persistent
database is in `vectorstore/`, so it survives app restarts.

Semantic similarity search compares the question vector with stored chunk
vectors. The default **Top K** is 5. An optional cosine-similarity threshold
filters out weak matches. Similarity and distance are shown with each retrieved
chunk so you can inspect the evidence.

Uploading identical PDF bytes again is detected by a SHA-256 document ID. The
application skips extraction, embedding, and insertion for an already indexed
document. Deleting a document removes its vectors and its locally stored PDF.

### Gemini answers

`src/llm.py` sends Gemini the question and retrieved excerpts, including
application-generated source labels. The instructions tell Gemini to use only
the supplied context, explain simply, distinguish uncertainty, and avoid
inventing facts or citations. The default model is `gemini-3.8-flash`; set
`GEMINI_MODEL` in `.env` or use **Settings** to choose another supported model.
Temporary Gemini 503 availability errors are retried up to three times with
short exponential delays; persistent errors are shown in the chat.
If no relevant context is found, the application returns a clear not-found
answer without calling Gemini.

The source list shown below an answer is built from ChromaDB metadata, not
generated by Gemini. Retrieved excerpts are sent to Google's Gemini API when
you ask a question; PDFs, embeddings, and the vector database otherwise remain
on your machine.

## Installation

Python **3.11 or newer** is required.

### macOS and Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The first embedding or retrieval operation may download model files and can
take a few minutes. The models run locally after download.

## Environment setup

Copy `.env.example` to `.env` and add a Google AI Studio API key:

```bash
cp .env.example .env
```

```dotenv
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.8-flash
```

Never commit `.env` or paste its key into source code. `.env`, uploaded PDFs,
and ChromaDB data are excluded by `.gitignore`.

## Run the application

From the project directory, with the virtual environment active:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (normally
`http://localhost:8501`). In **Documents**, select one or more PDFs and choose
**Process selected PDFs**. The progress panel reports extraction, chunking,
local embedding, and storage. Open **Chat** to ask questions and inspect
retrieved passages. **Settings** controls chunk size, overlap, Top K, the
similarity threshold, embedding model, and Gemini model.

This workspace folder is the PDF_RAG project root. Uploads and the vectorstore
are created automatically when needed.

## Tests

Run the automated tests with:

```bash
python -m unittest discover -s tests -v
```

The tests use small temporary PDFs and temporary ChromaDB directories. Gemini
requests are mocked in tests; no API call is required to run the test suite.

## Retrieval evaluation

Open **Evaluation** in the Streamlit sidebar. Enter one question per line and
one relevant text phrase per question in the same order. The evaluator searches
the top five chunks and reports:

- **Hit Rate @3**: the fraction of questions whose relevant phrase appears in
  the first three retrieved chunks.
- **Hit Rate @5**: the fraction of questions whose relevant phrase appears in
  the first five retrieved chunks.

Each question also shows its hit values, the rank of the first matching chunk,
and the retrieved source pages. This starter evaluator uses case-insensitive
phrase matching as its relevance label; use distinctive phrases from your
document. A phrase match is a simple proxy, not a substitute for human relevance
judgments.

## Troubleshooting

- **Missing Gemini API key:** confirm `.env` is in the project root and contains
  `GEMINI_API_KEY`, then restart Streamlit.
- **Gemini model returns 404:** set `GEMINI_MODEL=gemini-3.8-flash` in `.env`
  or choose a currently supported model in **Settings**.
- **Gemini returns 503 UNAVAILABLE:** the app retries briefly; if Gemini remains
  busy, wait a little and submit the question again.
- **Scanned PDF or no text found:** OCR the PDF first; PyMuPDF extracts existing
  text but does not perform OCR.
- **Password-protected or corrupted PDF:** upload a valid, unlocked copy.
- **Model download fails:** check internet access and available disk space, then
  retry. Embedding and reranker models are cached locally.
- **Embedding model mismatch:** select the model used for the indexed vectors,
  or delete the stored documents and upload them again with the new model.
- **No relevant context found:** check that the correct PDF is indexed, reduce
  the similarity threshold, or ask a question using terms from the document.
- **Reset local document data:** use the app's Delete buttons to remove a
  document and its vectors. The `data/uploads/` and `vectorstore/` directories
  are local runtime data and should not be committed.
