"""app.py - Streamlit web interface for the RAG assistant."""

import time

import streamlit as st

from rag import LLM_MODEL, TOP_K, answer_question, build_store

st.set_page_config(page_title="PixelPort Help Assistant", page_icon="🎮")

EXAMPLES = [
    "How long do I have to get a refund?",
    "How do I turn on two-factor authentication?",
    "Do gift cards expire?",
]


@st.cache_resource(show_spinner="Loading the embedding model and indexing documents...")
def get_store():
    """Built once and reused: Streamlit reruns this script after every interaction."""
    return build_store()


store = get_store()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "processed_uploads" not in st.session_state:
    st.session_state.processed_uploads = set()


def show_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"📄 Sources ({len(sources)})"):
        for i, s in enumerate(sources, start=1):
            st.markdown(f"**[{i}] {s['source']}** · chunk {s['chunk_id']} · "
                        f"similarity {s['score']:.2f}")
            st.caption(s["text"])


# ---------- Sidebar: knowledge base and uploads ----------
with st.sidebar:
    st.header("📚 Knowledge base")
    uploaded_files = st.file_uploader("Add documents (.txt, .md, .pdf)",
                                      type=["txt", "md", "pdf"],
                                      accept_multiple_files=True)
    for file in uploaded_files or []:
        if file.name in st.session_state.processed_uploads:
            continue  # already handled in an earlier rerun
        st.session_state.processed_uploads.add(file.name)
        if file.name in store.sources:
            st.info(f"{file.name} is already in the knowledge base.")
            continue
        with st.spinner(f"Indexing {file.name}..."):
            n_chunks = store.add_document(file, file.name)
        if n_chunks:
            st.success(f"Added {file.name} ({n_chunks} chunks)")
        else:
            st.warning(f"No readable text found in {file.name}")

    st.caption(f"{len(store.sources)} documents · {len(store.chunks)} chunks")
    for name in store.sources:
        st.markdown(f"- `{name}`")

    st.divider()
    st.caption(f"**Embeddings:** all-MiniLM-L6-v2 (local)  \n"
               f"**LLM:** {LLM_MODEL} via Groq  \n"
               f"**Retrieval:** top {TOP_K} chunks, cosine similarity")
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---------- Main area: chat ----------
st.title("🎮 PixelPort Help Assistant")
st.caption("Answers come only from the documents in the knowledge base, with sources. "
           "PixelPort is a fictional game store used as sample data.")

question = None
if not st.session_state.messages:
    st.markdown("**Try an example:**")
    for col, example in zip(st.columns(len(EXAMPLES)), EXAMPLES):
        if col.button(example):
            question = example

# Show the conversation so far
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            show_sources(msg["sources"])
            st.caption(f"⏱️ {msg['seconds']:.1f} s")

typed = st.chat_input("Ask about refunds, payments, account security...")
question = typed or question

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        start = time.perf_counter()
        with st.spinner("Searching the documents and writing an answer..."):
            try:
                result = answer_question(store, question)
            except Exception as error:
                st.error(f"Something went wrong: {error}")
                st.stop()
        seconds = time.perf_counter() - start
        sources = [] if result["refused"] else result["sources"]
        st.markdown(result["answer"])
        show_sources(sources)
        st.caption(f"⏱️ {seconds:.1f} s")

    st.session_state.messages.append({"role": "assistant", "content": result["answer"],
                                      "sources": sources, "seconds": seconds})
    
    