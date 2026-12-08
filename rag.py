"""
rag.py - the core RAG pipeline.

Load documents -> split into overlapping chunks -> embed with sentence-transformers
-> retrieve the most similar chunks (cosine similarity with NumPy)
-> generate a grounded, cited answer with a Groq LLM.
"""

import os
import re 
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

load_dotenv()  # reads GROQ_API_KEY (and optional GROQ_MODEL) from .env

# ---------- Settings ----------
DATA_DIR = Path(__file__).parent / "data"
SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

CHUNK_SIZE = 500      # characters per chunk
CHUNK_OVERLAP = 75    # characters shared by neighbouring chunks (15%)
TOP_K = 3             # chunks retrieved per question
MIN_SCORE = 0.2       # chunks below this similarity are treated as irrelevant

REFUSAL = "I don't have enough information in the provided documents."

SYSTEM_PROMPT = f"""You are a helpful assistant that answers questions using ONLY the numbered context passages provided by the user.

Rules:
1. Use only facts stated in the context. Never use outside knowledge, even if you know the answer.
2. Answer the question directly in 1-3 sentences. Only include details needed to answer it.
3. After each fact, cite the passage number in square brackets, for example [1] or [2][3]. Do not use any other citation format.
4. If the context does not contain the answer, reply with exactly this sentence and nothing else:
{REFUSAL}"""


# ---------- 1. Loading ----------
def read_document(file, filename: str) -> str:
    """Return the text of a .txt, .md or .pdf file. `file` is any binary file-like object."""
    if Path(filename).suffix.lower() == ".pdf":
        reader = PdfReader(file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return file.read().decode("utf-8", errors="ignore")


# ---------- 2. Chunking ----------
def chunk_text(text: str, source: str, chunk_size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """Split text into overlapping chunks of about `chunk_size` characters, without cutting words."""
    text = " ".join(text.split())  # collapse newlines and repeated spaces
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):                       # don't cut a word in half
            last_space = text.rfind(" ", start, end)
            if last_space > start:
                end = last_space
        chunks.append({"text": text[start:end].strip(), "source": source,
                       "chunk_id": len(chunks) + 1})
        if end >= len(text):
            break
        next_start = end - overlap                # step back to create the overlap
        space = text.find(" ", next_start, end)   # ...and begin at a word boundary
        if space != -1:
            next_start = space + 1
        start = max(next_start, start + 1)        # always move forward
    return chunks


# ---------- 3. Embedding + vector store ----------
class VectorStore:
    """Keeps chunks and their embeddings side by side: row i of `vectors` belongs to chunks[i]."""

    def __init__(self, model: SentenceTransformer):
        self.model = model
        self.chunks: list[dict] = []
        self.vectors: np.ndarray | None = None

    @property
    def sources(self) -> list[str]:
        return sorted({c["source"] for c in self.chunks})

    def add(self, new_chunks: list[dict]) -> None:
        if not new_chunks:
            return
        new_vectors = self.model.encode([c["text"] for c in new_chunks],
                                        normalize_embeddings=True)
        self.vectors = (new_vectors if self.vectors is None
                        else np.vstack([self.vectors, new_vectors]))
        self.chunks.extend(new_chunks)

    def add_document(self, file, filename: str) -> int:
        """Read, chunk and embed one document. Returns the number of chunks added."""
        chunks = chunk_text(read_document(file, filename), source=filename)
        self.add(chunks)
        return len(chunks)

    # ---------- 4. Retrieval ----------
    def search(self, question: str, k: int = TOP_K) -> list[dict]:
        if self.vectors is None:
            return []
        q = self.model.encode(question, normalize_embeddings=True)
        scores = self.vectors @ q                # cosine similarity (vectors are normalized)
        top = np.argsort(scores)[::-1][:k]       # positions of the k highest scores
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]


def build_store(data_dir: Path = DATA_DIR) -> VectorStore:
    """Load the embedding model and index every supported file in data/."""
    store = VectorStore(SentenceTransformer(EMBEDDING_MODEL))
    for path in sorted(data_dir.iterdir()):
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            with open(path, "rb") as f:
                store.add_document(f, path.name)
    return store


# ---------- 5. Generation ----------
def build_context(results: list[dict]) -> str:
    return "\n\n".join(f"[{i}] (source: {r['source']})\n{r['text']}"
                       for i, r in enumerate(results, start=1))


def generate_answer(question: str, results: list[dict]) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key == "your_key_here":
        raise RuntimeError("GROQ_API_KEY is missing. Add your key to the .env file.")
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0.1,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",
             "content": f"Context:\n{build_context(results)}\n\nQuestion: {question}"},
        ],
    )
    answer = response.choices[0].message.content.strip()
    # Safety net: convert citations like 【2†L1-L3】 into [2]
    return re.sub(r"【(\d+)[^】]*】", r"[\1]", answer)


def is_refusal(answer: str) -> bool:
    return REFUSAL.lower() in answer.replace("\u2019", "'").lower()


def answer_question(store: VectorStore, question: str, k: int = TOP_K) -> dict:
    """Full RAG pipeline for one question: retrieve, then generate."""
    results = store.search(question, k)
    relevant = [r for r in results if r["score"] >= MIN_SCORE]
    if not relevant:  # nothing similar enough: refuse without calling the LLM
        return {"answer": REFUSAL, "sources": [], "refused": True}
    answer = generate_answer(question, relevant)
    return {"answer": answer, "sources": relevant, "refused": is_refusal(answer)}


# ---------- Quick test in the terminal: python rag.py ----------
if __name__ == "__main__":
    store = build_store()
    print(f"Loaded {len(store.chunks)} chunks from: {', '.join(store.sources)}\n")
    while True:
        question = input("Question (or 'q' to quit): ").strip()
        if question.lower() in {"q", "quit", "exit"}:
            break
        if not question:
            continue
        result = answer_question(store, question)
        print("\nAnswer:", result["answer"])
        for i, s in enumerate(result["sources"], start=1):
            print(f"  [{i}] {s['source']} (chunk {s['chunk_id']}, score {s['score']:.2f})")
        print()
