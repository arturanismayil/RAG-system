# PixelPort Help Assistant: RAG Web Application

A Retrieval-Augmented Generation (RAG) web application that answers questions using only a set of provided documents. Each answer cites its sources, and questions outside the documents are declined. The application runs at zero cost, using local embeddings and the free Groq API.

The sample knowledge base consists of five help-center documents for **PixelPort, a fictional PC game store**.

![Application screenshot](screenshots/1_refund_with_sources.png)

## Architecture

| Component | Implementation |
|---|---|
| User interface | Streamlit |
| Document loading | `.txt`, `.md` and `.pdf` (pypdf); new files can be uploaded in the UI |
| Chunking | 500-character chunks with 75-character overlap |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2`, run locally |
| Retrieval | In-memory NumPy store; top 3 chunks by cosine similarity |
| Generation | Groq API, `openai/gpt-oss-120b`, temperature 0.1 |

**Pipeline:** documents are chunked and embedded once at startup. Each question is embedded with the same model and compared with all chunks; the three most similar chunks are passed to the LLM with the question. The LLM is instructed to answer only from these chunks, cite them as `[1]`, `[2]`, and otherwise reply *"I don't have enough information in the provided documents."* If no chunk reaches a minimum similarity score, the application declines without calling the LLM.

## Installation and Launch

Requirements: Python 3.10 or newer and a free Groq API key from [console.groq.com](https://console.groq.com/keys).

```bash
git clone https://github.com/arturanismayil/RAG-system.git
cd RAG-system
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

Before the last command, open `.env` and add your key: `GROQ_API_KEY=your_key`. Any Python 3.10+ can be used instead of `python3.12`. On Windows, activate with `.venv\Scripts\activate` and use `copy` instead of `cp`.

The application opens at http://localhost:8501. The embedding model downloads automatically on the first run.

To run it again later, once the setup above has been done, run this from the folder that contains `RAG-system`:

```bash
cd RAG-system && source .venv/bin/activate && streamlit run app.py
```

## Example Questions and Answers

| Question | Answer | Result |
|---|---|---|
| How long do I have to get a refund? | 14 days from purchase, provided the game was played for less than 2 hours [2][3]. | Answered from `refund_policy.md` |
| Do gift cards expire, and how much money can I keep in my wallet? | Gift cards never expire [2], and the wallet can hold up to 500 USD [3]. | Combined two documents |
| What is the capital of France? | I don't have enough information in the provided documents. | Correctly declined |
| When does the summer sale start? (after uploading `summer_sale.txt`) | The summer sale starts on 1 July [1]. | Uploaded file used immediately |

Response times in testing were 0.5–2.2 seconds.

| Cited sources | Out-of-scope question | Uploaded document |
|---|---|---|
| ![](screenshots/1_refund_with_sources.png) | ![](screenshots/3_out_of_scope_refusal.png) | ![](screenshots/4b_after_upload.png) |

## Design Choices

**Chunk size (500 characters, 15% overlap)**
- Each chunk holds roughly one rule or section of a help-center document, so every embedding represents a single topic and retrieval remains precise.
- The size stays well within the 256-token input limit of `all-MiniLM-L6-v2`, so no text is truncated during embedding.
- The overlap preserves context for sentences near chunk boundaries, and boundaries are aligned to whole words.
- Three chunks of this size keep the prompt short, which keeps responses fast and focused.

**Improvement for production:** replace the in-memory store with a persistent vector database such as ChromaDB. Documents would no longer need to be re-embedded at every restart, uploaded files would be retained, and search would scale to large collections through approximate nearest-neighbour indexing.

## Note on AI Usage

AI tools (Claude and Claude Code) were used to assist with planning, coding, debugging and testing, as encouraged in the assignment. All components were tested and understood by the author.