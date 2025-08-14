# app.py
import os
import pickle
import numpy as np
import faiss
import pdfplumber
import streamlit as st
from dotenv import load_dotenv
import openai

# ---- Load API Key ----
load_dotenv()
from dotenv import load_dotenv
import os
import openai

load_dotenv()  # loads .env
openai.api_key = os.getenv("OPENAI_API_KEY")
if not openai.api_key:
    st.error("OPENAI_API_KEY not found. Please put it in a .env file.")
openai.api_key = openai.api_key

# ---- Config ----
EMBED_MODEL = "text-embedding-3-small"  # OpenAI embeddings
CHAT_MODEL = "gpt-3.5-turbo"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 5
INDEX_DIR = "indexes"
os.makedirs(INDEX_DIR, exist_ok=True)

# ---- Functions ----
def extract_text_by_page(pdf_file):
    texts = []
    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            t = page.extract_text() or ""
            texts.append(t)
    return texts

def chunk_page_texts(page_texts, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    for page_idx, text in enumerate(page_texts):
        text = text.strip()
        if not text:
            continue
        step = chunk_size - overlap
        for start in range(0, len(text), step):
            chunk = text[start:start + chunk_size]
            if chunk.strip():
                chunks.append({"text": chunk, "page": page_idx + 1})
            if start + chunk_size >= len(text):
                break
    return chunks

def get_embeddings(texts, batch_size=32):
    """Get embeddings from OpenAI v1 API."""
    print("Using v1 API get_embeddings")  # debug line
    all_embeds = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        resp = openai.embeddings.create(
            model=EMBED_MODEL,
            input=batch
        )
        embeds = [d.embedding for d in resp.data]
        all_embeds.extend(embeds)
    arr = np.array(all_embeds, dtype="float32")
    # normalize
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return arr / norms

def build_faiss_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index

def save_index(index, chunks, name="default"):
    faiss.write_index(index, f"{INDEX_DIR}/{name}.faiss")
    with open(f"{INDEX_DIR}/{name}_chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

def load_index(name="default"):
    idx_path = f"{INDEX_DIR}/{name}.faiss"
    chunks_path = f"{INDEX_DIR}/{name}_chunks.pkl"
    if not os.path.exists(idx_path) or not os.path.exists(chunks_path):
        return None, None
    index = faiss.read_index(idx_path)
    with open(chunks_path, "rb") as f:
        chunks = pickle.load(f)
    return index, chunks

def search_index(index, query_embedding, k=TOP_K):
    qn = query_embedding.astype("float32")
    qn = qn / np.linalg.norm(qn)
    D, I = index.search(np.array([qn]), k)
    return D[0], I[0]

def generate_answer(question, retrieved_chunks):
    context_parts = []
    for c in retrieved_chunks:
        context_parts.append(f"--- Page {c['page']} ---\n{c['text']}\n")
    context_text = "\n".join(context_parts)

    system_prompt = (
        "You are StudyMate, a helpful assistant that answers questions using ONLY the provided context. "
        "Cite page numbers in square brackets after facts, e.g. [p.3]. "
        "If the answer is not in the context, say you cannot find it."
    )
    user_prompt = f"Context:\n{context_text}\n\nQuestion: {question}\n\nAnswer concisely and cite pages where relevant."

    res = openai.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        max_tokens=400,
        temperature=0.0,
    )
    return res.choices[0].message.content.strip()

# ---- Streamlit UI ----
st.set_page_config(page_title="StudyMate", layout="wide")
st.title("📚 StudyMate — AI PDF Q&A")

col1, col2 = st.columns([2, 1])

with col1:
    uploaded = st.file_uploader("Upload PDF", type=["pdf"])
    index_name = st.text_input("Index name (for saving/loading)", value="default")
    build_btn = st.button("Build / Rebuild Index")
    load_btn = st.button("Load Existing Index")

    if load_btn:
        index, chunks = load_index(index_name)
        if index is None:
            st.warning("No saved index found.")
        else:
            st.success(f"Loaded index '{index_name}' with {len(chunks)} chunks.")

    if uploaded and build_btn:
        st.info("Extracting text...")
        page_texts = extract_text_by_page(uploaded)
        chunks = chunk_page_texts(page_texts)
        st.write(f"Created {len(chunks)} chunks.")

        st.info("Creating embeddings (this may take time)...")
        texts = [c["text"] for c in chunks]
        embeddings = get_embeddings(texts)
        st.info("Building FAISS index...")
        index = build_faiss_index(embeddings)
        save_index(index, chunks, name=index_name)
        st.success(f"Index '{index_name}' saved.")

with col2:
    st.subheader("Ask a Question")
    question = st.text_area("Enter your question:", height=120)
    if st.button("Ask"):
        index, chunks = load_index(index_name)
        if index is None or chunks is None:
            st.error("Index not found. Build or load an index first.")
        else:
            st.info("Searching relevant chunks...")
            q_emb = get_embeddings([question])[0]
            D, I = search_index(index, q_emb, k=TOP_K)
            retrieved = [chunks[idx] for idx in I if 0 <= idx < len(chunks)]

            st.write("### Top Retrieved Chunks")
            for r in retrieved:
                snippet = r['text'][:400].replace("\n", " ")
                st.write(f"**Page {r['page']}** — {snippet}{'...' if len(r['text']) > 400 else ''}")

            st.info("Generating answer...")
            answer = generate_answer(question, retrieved)
            st.write("### Answer")
            st.markdown(answer)
