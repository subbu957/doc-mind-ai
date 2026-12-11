# DocuMind AI – Intelligent PDF Question Answering System

![DocuMind AI Overview](assets/documind-preview.png)

**DocuMind AI** is a Retrieval-Augmented Generation (RAG) web application that lets you upload one or more PDF documents and ask natural-language questions grounded strictly in their contents, complete with verifiable document names, page numbers, and retrieved source excerpts.

---

## Key Features

- **Multi-PDF Upload & Validation:** Upload multiple `.pdf` files with extension, size limit (`20 MB` default), `%PDF-` header verification, and path-traversal filename sanitization.
- **Resilient PyPDF Text Extraction:** Extracts and cleans text page-by-page while preserving page numbers and filenames; clearly flags empty, corrupted, password-protected, and scanned image-only PDFs (explaining that OCR is required).
- **Configurable LangChain Text Chunking:** Splits extracted text with `RecursiveCharacterTextSplitter` (default `800` characters, `150` overlap) while retaining `chunk_id`, `document_name`, and `page_number`.
- **Local Sentence Transformers Embeddings:** Generates L2-normalized `all-MiniLM-L6-v2` vectors locally with SHA-256 content caching and file-hash deduplication to skip unchanged documents.
- **FAISS Vector Index & Safe Persistence:** Performs fast cosine-similarity top-k search (`IndexFlatIP`), supports document removal with automatic index rebuilding, and persists safely via `index.faiss` + SHA-256-verified `metadata.json` (never `pickle`).
- **Grounded Gemini Answers & Citations:** Uses the official `google-genai` SDK (`gemini-3.5-flash-lite` default) with strict grounding instructions, prompt-injection boundaries, retry handling for transient rate limits, conversation history for follow-ups, and expandable source citation cards.
- **Modern Dark Navy Dashboard:** Custom Streamlit + CSS3 interface with KPI cards, expandable text preview, document management, adjustable RAG sliders, and clear error/status notifications.

---

## System Architecture

```mermaid
flowchart TD
    A["User Uploads PDF(s)"] --> B["PDF Processor (PyPDF + Validation)"]
    B --> C["Text Chunker (LangChain Recursive Splitter)"]
    C --> D["Embedding Service (Sentence Transformers)"]
    D --> E["FAISS Vector Store (IndexFlatIP + JSON Metadata)"]
    F["User Question"] --> D
    D --> G["Similarity Search (Top-K Chunks)"]
    E --> G
    G --> H["RAG Prompt Builder (Untrusted Context Delimiters)"]
    H --> I["Google Gemini API (google-genai)"]
    I --> J["Grounded Answer + Verified Page Citations"]
```

### Folder Structure

```text
documind-ai/
├── app.py                   # Streamlit dashboard & chat UI
├── config.py                # Centralized environment settings & logging
├── Dockerfile               # Always-on Docker image (Hugging Face Spaces / Render / Railway)
├── .dockerignore            # Excludes .venv, secrets, and runtime data from Docker builds
├── render.yaml              # One-click Render Docker web service blueprint
├── pyproject.toml           # Pytest & Ruff configuration
├── requirements.txt         # Python package dependencies
├── .env.example             # Local environment variable template
├── .gitignore               # Excludes secrets (.env, secrets.toml), .venv, and runtime data
├── README.md                # Documentation & deployment guide
├── .github/workflows/
│   └── ci.yml               # GitHub Actions lint & pytest CI workflow
├── .streamlit/
│   ├── config.toml          # Dark navy/blue theme & upload limits
│   └── secrets.toml.example # Streamlit Community Cloud secrets template
├── assets/
│   ├── documind-preview.png # Project overview & dashboard preview image
│   └── style.css            # Custom CSS3 dashboard, cards, and citation styling
├── data/
│   ├── .gitkeep
│   ├── uploads/             # Optional upload storage (ignored by Git)
│   └── vector_store/        # Persisted FAISS index + metadata.json (ignored by Git)
├── src/
│   ├── __init__.py
│   ├── pdf_processor.py     # Validation, cleaning, and page-level PyPDF extraction
│   ├── text_chunker.py      # LangChain chunking with document & page metadata
│   ├── embeddings.py        # Sentence Transformers encoding + SHA-256 caching
│   ├── vector_store.py      # FAISS index CRUD, top-k search, rebuild, safe persistence
│   ├── document_manager.py  # Multi-PDF deduplication, lifecycle & index sync
│   ├── llm_service.py       # Official Google GenAI wrapper & error handling
│   └── rag_pipeline.py      # End-to-end retrieval, prompt assembly & citations
└── tests/
    ├── __init__.py
    ├── test_phase1_setup.py
    ├── test_pdf_processor.py
    ├── test_text_chunker.py
    ├── test_vector_store.py
    └── test_rag_pipeline.py
```

---

## Complete RAG Workflow

1. **PDF Upload & Validation:** Uploaded PDFs are validated for `.pdf` extension, non-zero size, max size (`20 MB`), and `%PDF-` signature.
2. **Text Extraction & Cleaning:** `PyPDF` reads text per page, normalizes whitespace, and detects scanned/image-only or empty documents.
3. **Chunking:** `RecursiveCharacterTextSplitter` splits each page into overlapping chunks (`800` chars / `150` overlap) tagged with filename, page number, and unique `chunk_id`.
4. **Embedding Generation:** `SentenceTransformer("all-MiniLM-L6-v2")` converts chunks into unit-normalized `384`-dimensional vectors (caching unchanged chunks and skipping unchanged PDFs).
5. **Vector Indexing:** Vectors and chunk metadata are stored in FAISS `IndexFlatIP` and optionally saved alongside SHA-256-verified JSON metadata.
6. **Semantic Retrieval:** User questions are embedded with the same model and matched against FAISS to retrieve the top-`k` (`4` default) relevant chunks.
7. **Grounded Generation:** Retrieved chunks (wrapped inside `<retrieved_document_context>` untrusted delimiters) plus recent chat turns are sent to Google Gemini with strict instructions to rely only on retrieved text and cite filename + page number.
8. **Fallback Behavior:** If no relevant context exists, DocuMind AI responds with:
   `"I couldn't find sufficient information in the uploaded documents."`

---

## Technology Stack

- **Language:** Python 3.11+ (verified on Python 3.13.1)
- **Frontend:** Streamlit, HTML5, CSS3
- **PDF Parsing:** `pypdf`
- **Chunking & Abstractions:** `langchain`, `langchain-core`, `langchain-text-splitters`
- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`), `numpy`
- **Vector Store:** `faiss-cpu`
- **LLM:** Official `google-genai` SDK (`gemini-3.5-flash-lite`)
- **Validation & Testing:** `pydantic`, `python-dotenv`, `pytest`, `ruff`

---

## Installation & Environment Setup

### 1. Clone and enter the project directory

```powershell
cd documind-ai
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Configure your Gemini API key

Copy `.env.example` to `.env` and set your real API key:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
EMBEDDING_MODEL_NAME=all-MiniLM-L6-v2
CHUNK_SIZE=800
CHUNK_OVERLAP=150
TOP_K_RESULTS=4
MAX_FILE_SIZE_MB=20
LOG_LEVEL=INFO
```

> **Security Note:** Never commit `.env` or `.streamlit/secrets.toml` to version control. Both are excluded in `.gitignore`.

---

## Running the Application & Tests

### Start the Streamlit Dashboard

```powershell
streamlit run app.py
```

Open **`http://localhost:8501`** in your browser.

### Run the Automated Test Suite

Tests cover PDF validation/extraction, chunking, embeddings, FAISS storage/persistence, RAG prompt grounding, API error handling (using mocked Gemini responses to avoid spending API credits), and Streamlit UI interactions:

```powershell
pytest -v
```

Lint check:
```powershell
ruff check .
```

---

## Application Preview & Screenshots

![DocuMind AI Dashboard Preview](assets/documind-preview.png)

Once the app is running at `http://localhost:8501`, the dashboard presents:
- **Sidebar Panel:** DocuMind AI logo, multi-PDF uploader, **Process & Index PDFs** button, uploaded documents list with per-document remove buttons, and adjustable Chunk Size / Overlap / Top-K sliders.
- **Main Dashboard:** Hero header, KPI summary cards (`Uploaded Documents`, `Indexed Pages`, `FAISS Vector Chunks`, `Active LLM`, `Questions Asked`), collapsible **Inspect Extracted Document Text** preview, conversational chat bubbles, and expandable **Retrieved Source Citations** showing PDF filename, page number, similarity score, and retrieved passage text.

---

## Example Questions & Expected Behavior

| Question | Behavior |
|---|---|
| *"What is the refund window described in the policy?"* | Retrieves matching chunks from `policy.pdf`, answers concisely using only that text, and cites `policy.pdf · Page 2` with the exact excerpt. |
| *"Compare the architecture in doc A and pricing in doc B."* | Retrieves top-k chunks across multiple PDFs and cites both source filenames and page numbers. |
| *"What about the monthly fee?"* (follow-up) | Uses conversation history plus newly retrieved FAISS context to answer cleanly. |
| *"Who won the 1998 World Cup?"* (not in PDFs) | Responds strictly with: `"I couldn't find sufficient information in the uploaded documents."` |

---

## Known Limitations

- **Scanned / Image-Only PDFs:** PyPDF extracts embedded text streams only; scanned PDFs without a text layer trigger an explicit OCR-required warning rather than silently failing.
- **Local Single-Node Storage:** FAISS runs in-process and persists locally in `data/vector_store/`, intended for single-instance or moderate document collections rather than multi-tenant distributed deployments.
- **External API Dependency:** Answer generation requires internet connectivity and a valid Google Gemini API quota; embeddings run locally via Sentence Transformers.
- **Large Model Cold Start:** On the very first run, `all-MiniLM-L6-v2` (~90 MB) is downloaded once from HuggingFace Hub if not already cached locally.

---

## GitHub Preparation & Deployment

### Preparing for GitHub

1. Initialize and verify ignored secrets before staging:
   ```powershell
   git init
   git status
   git check-ignore -v .env .streamlit/secrets.toml .venv data/uploads/sample.pdf
   ```
2. Commit and push to your repository:
   ```powershell
   git add .
   git commit -m "Initial release of DocuMind AI RAG PDF QA system"
   git branch -M main
   git remote add origin https://github.com/<your-username>/documind-ai.git
   git push -u origin main
   ```

### Deploying to Streamlit Community Cloud

1. Ensure the `documind-ai` codebase is pushed to GitHub (`main`).
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Set:
   - **Repository:** `subbu957/doc-mind-ai`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Open **Advanced settings → Secrets** and paste the template from `.streamlit/secrets.toml.example` with your real `GEMINI_API_KEY`.
5. Click **Deploy**. `app.py` automatically reads `st.secrets` via `sync_streamlit_secrets()` so no `.env` file is needed in cloud hosting.

### Always-On Docker Deployment (Hugging Face Spaces / Render / Railway)

Because Streamlit Community Cloud's free tier sleeps after periods of inactivity—and **Vercel** cannot run persistent Streamlit WebSocket servers or PyTorch/FAISS serverless bundles—use the included `Dockerfile` for always-available hosting:

- **Hugging Face Spaces (Docker SDK, free tier stays warm far longer):**
  1. Create a new Space on [huggingface.co/new-space](https://huggingface.co/new-space) and select **Docker**.
  2. Push or sync `subbu957/doc-mind-ai` to the Space, set variable `PORT=7860` (or `app_port: 8501` in Space settings), and add `GEMINI_API_KEY` under **Settings → Variables and secrets**.
- **Render (`render.yaml` Blueprint):**
  1. Connect `subbu957/doc-mind-ai` on [dashboard.render.com](https://dashboard.render.com) → **New → Blueprint**.
  2. Supply your `GEMINI_API_KEY` when prompted (`sync: false` in `render.yaml`) and deploy (`healthCheckPath: /_stcore/health`).

> **Note on Vercel:** Vercel is designed for static/Next.js sites and short-lived serverless functions (250–500 MB limit), so it cannot host `streamlit run app.py` + `torch` + `faiss-cpu`. Disconnect the old Vercel Git integration if linked to avoid failed Vercel build alerts on `main`.
