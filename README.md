# AskMyPDF — AI-Based PDF Question Answering System (RAG)

![AskMyPDF Logo](assets/logo_rounded.png)

## 1. Project Overview

The AI-Based PDF Question Answering System is a web-based application that allows users to upload PDF documents and ask questions related to their content.

The system uses Retrieval-Augmented Generation (RAG), Natural Language Processing (NLP), and locally running Large Language Models (LLMs) to retrieve relevant information from uploaded documents and generate accurate, context-based answers with page references.

## 2. Objectives

- Develop an AI-powered PDF question-answering application.
- Extract and process text from PDF documents page-by-page.
- Convert document text into numerical embeddings.
- Store and retrieve relevant document information using a FAISS vector database.
- Generate answers using a locally running Large Language Model (`qwen2.5:1.5b` via Ollama).
- Display relevant document names, page references, and retrieved excerpts.
- Provide an interactive and user-friendly Streamlit web interface with persistent SQLite chat history.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.11 | Backend programming |
| Streamlit | Web application interface |
| PyMuPDF (`pymupdf`) | PDF text extraction |
| RapidOCR (`rapidocr-onnxruntime`) | Local OCR fallback for scanned/image PDFs |
| Sentence Transformers (`all-MiniLM-L6-v2`) | Text embedding generation |
| FAISS (`faiss-cpu`) | Vector database and cosine similarity search |
| Ollama | Local AI model execution |
| Qwen2.5 1.5B | Language model |
| SQLite | User authentication (`scrypt`) & per-user chat history |
| NumPy | Numerical vector operations |

## 4. System Requirements

### Hardware Requirements

- Processor: Intel Core i3 or above (recommended)
- RAM: Minimum 8 GB
- Storage: 5 GB free space recommended
- Graphics: Dedicated GPU not required

### Software Requirements

- Windows 10 (22H2 or newer for current Ollama support)
- Python 3.11
- Visual Studio Code
- Ollama
- Internet connection for initial package and model downloads

## 5. Project Architecture

1. User uploads one or more PDF documents.
2. PyMuPDF extracts text page-by-page and cleans formatting artifacts.
3. Extracted text is divided into overlapping, boundary-aware chunks.
4. Sentence Transformers converts chunks into L2-normalized embeddings.
5. Embeddings and metadata are persisted in FAISS (`vector_database/`).
6. User enters a natural-language question.
7. The question is converted into an embedding.
8. FAISS retrieves the top-K most relevant document chunks (optionally filtered by selected PDFs).
9. Retrieved content and brief conversation history are passed to the local Ollama LLM.
10. The LLM streams a grounded answer based strictly on the retrieved context.
11. The answer, source filenames, page references, and excerpts are displayed and saved to SQLite (`database/chat_history.db`).

## 6. Project Folder Structure

```text
AskMyPdf/
│
├── app.py                # Streamlit web UI (Deep Midnight theme, auth & chat)
├── auth.py               # SQLite user authentication (salted scrypt hashing)
├── pdf_processor.py      # PDF saving, text extraction, RapidOCR fallback & chunking
├── embeddings.py         # Sentence Transformers embedding generation
├── vector_store.py       # Persistent FAISS index with cross-tab sync & dedup
├── chatbot.py            # Ollama LLM streaming client & per-user SQLite chat history
│
├── assets/               # Custom AskMyPDF logo assets
├── .streamlit/           # Streamlit dark theme configuration
├── uploaded_pdfs/        # Stored PDF documents (gitignored)
├── vector_database/      # faiss.index and metadata.json (gitignored)
├── database/             # chat_history.db (gitignored)
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 7. Installation and Setup

### Step 1: Open the Project Folder

Open `d:\pcs\pdf` in Visual Studio Code and open a terminal.

### Step 2: Create a Virtual Environment

```powershell
python -m venv venv
```

### Step 3: Activate the Virtual Environment

```powershell
venv\Scripts\activate
```

### Step 4: Install Required Libraries

```powershell
pip install -r requirements.txt
```

### Step 5: Install Ollama

Download and install Ollama from:

https://ollama.com/download

### Step 6: Download the AI Model

```powershell
ollama pull qwen2.5:1.5b
```

### Step 7: Run the Application

```powershell
streamlit run app.py
```

The application will open automatically in your web browser (default: `http://localhost:8501`).

## 8. Key Features

- User Sign In & Create Account authentication (`scrypt` salted password hashing in SQLite).
- Per-user isolated chat history with multi-session management and Markdown export.
- Multiple PDF document upload with SHA-256 duplicate detection.
- Automatic local OCR fallback (`rapidocr-onnxruntime`) for scanned and screenshot PDFs.
- Page-wise text extraction and overlap-aware chunking with live indexing progress.
- Semantic search using normalized embeddings and FAISS cosine similarity with cross-tab sync.
- Document filter to search across all PDFs or specific uploaded files.
- Per-document removal (cleans both the uploaded file and FAISS index).
- Real-time streaming responses from local Ollama (`qwen2.5:1.5b` or any installed model).
- Inline source badges and expandable retrieved excerpts with `% match` scores.
- Deep Midnight Glass dark UI theme with custom **AskMyPDF** logo.
- Configurable chunk size, overlap, top-K excerpts, similarity threshold, temperature, and OCR toggle.
- No paid API subscription required.

## 9. Troubleshooting

- **"Ollama Offline" in sidebar:** Launch the Ollama desktop app or run `ollama serve` in a terminal.
- **Model not found:** Run `ollama pull qwen2.5:1.5b` and verify with `ollama list`.
- **No selectable text found:** Enable **OCR for scanned/image PDFs** in **Settings & OCR** (enabled by default).
- **First-run delay:** Sentence Transformers downloads `all-MiniLM-L6-v2` (~80 MB) once and caches it locally.
- **Embedding dimension mismatch:** If you switch embedding models later, click **Clear All Indexed PDFs** so FAISS rebuilds with the new vector dimension.

## 10. Future Enhancements

- Support for Word (`.docx`) and text documents.
- Per-user document isolation in FAISS.
- Multilingual question answering.
- Voice-based interaction.
- Automatic document summarization.
- Export answers as PDF.
- Automated answer evaluation and accuracy metrics.

## 11. Author

**Project:** MCA Final Year Project  
**Project Title:** AI-Based PDF Question Answering System Using Retrieval-Augmented Generation (RAG)  
**Programming Language:** Python  
**Project Domain:** Artificial Intelligence and Natural Language Processing

---

*This project is developed for academic and educational purposes as part of the Master of Computer Applications (MCA) programme.*
