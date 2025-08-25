import os
import io
import json
import time
import base64
import streamlit as st
from langdetect import detect
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
from huggingface_hub import InferenceClient

# --- Config ---
HF_TOKEN = st.secrets.get("HF_TOKEN", os.getenv("HF_TOKEN", ""))
MODEL_ID = st.secrets.get("MODEL_ID", os.getenv("MODEL_ID", "meta-llama/Meta-Llama-3.1-8B-Instruct"))
assert HF_TOKEN, "Set HF_TOKEN in .streamlit/secrets.toml or Streamlit Cloud Secrets"
client = InferenceClient(model=MODEL_ID, token=HF_TOKEN)
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

st.set_page_config(page_title="Sahayak – Study Buddy (Multilingual)", page_icon="📚", layout="wide")
st.title("📚 Sahayak — Multilingual Study Buddy")
st.caption("Uploads → Summary → Q&A • Answers in your input language automatically")

# --- Helpers ---
def extract_text(file) -> str:
    name = file.name.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(file)
        return "\n".join([page.extract_text() or "" for page in reader.pages])
    elif name.endswith((".txt", ".md")):
        return file.read().decode("utf-8", errors="ignore")
    else:
        return file.read().decode("utf-8", errors="ignore")

def chunk_text(text, chunk_size=900, overlap=150):
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunk = words[i:i+chunk_size]
        chunks.append(" ".join(chunk))
        i += chunk_size - overlap
    return chunks if chunks else [text]

def build_faiss(chunks):
    vectors = embedder.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    return index, vectors

def top_k(context_chunks, index, query, k=5):
    qv = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    scores, idx = index.search(qv, k)
    return [context_chunks[i] for i in idx[0] if i < len(context_chunks)]

def detect_lang(sample_text: str, fallback="en"):
    try:
        lang = detect(sample_text.strip()[:400])
        return lang
    except:
        return fallback

def system_prompt(target_lang):
    # Keep the core instruction transparent for your report
    return f"""
You are SAHAYAK, a concise, kind study assistant for students in many Indic languages and English.
Always reply in the user's language: `{target_lang}`.
Capabilities: (1) concise summaries, (2) structured Q&A, (3) simple explanations, (4) bullet points.
When given context, use it strictly; if unsure, say so. Keep answers factual, cite inline 'From context'.
If asked for Q&A, generate high-quality exam-style questions + answers in `{target_lang}`.
If text seems mixed-language, prioritize `{target_lang}` but keep proper nouns as-is.
Avoid hallucinations; if context is irrelevant/missing, say what is missing.
Output must be clean, study-ready, and avoid overly flowery language.
"""

def chat_completion(messages, max_tokens=800):
    # Works with HF Inference API chat-compatible OSS models (e.g., Llama 3.1, Qwen2.5 Instruct)
    # Fallback to text-generation style if needed by the model.
    try:
        # Preferred: chat.completions style (many OSS instruct models on HF support it)
        resp = client.chat.completions.create(
            model=MODEL_ID,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.2,
        )
        return resp.choices[0].message.content
    except Exception:
        # Fallback: basic text generation with a concatenated prompt
        prompt = ""
        for m in messages:
            role = m["role"]
            content = m["content"]
            prompt += f"<|{role}|>\n{content}\n"
        out = client.text_generation(prompt=prompt, max_new_tokens=max_tokens, temperature=0.2)
        return out

def ask_llm(user_query, target_lang, context_blocks=None, task="answer"):
    sys = system_prompt(target_lang)
    context_str = "\n\n".join(context_blocks) if context_blocks else ""
    user_block = f"User Query ({target_lang}): {user_query}"
    if context_str:
        user_block += f"\n\n[Context]\n{context_str}\n[/Context]"

    if task == "summary":
        user_block += "\n\nTask: Provide a crisp study summary (bullets + brief paragraph) in the same language."
    elif task == "qna":
        user_block += "\n\nTask: Generate 8–12 exam-style Q&A (mix of MCQ/short/long) with answers and 1-line justifications."

    messages = [
        {"role": "system", "content": sys},
        {"role": "user", "content": user_block}
    ]
    return chat_completion(messages)

# --- UI ---
with st.sidebar:
    st.header("📥 Upload study material")
    files = st.file_uploader("PDF/TXT/MD", type=["pdf","txt","md"], accept_multiple_files=True)
    st.markdown("---")
    default_model = MODEL_ID
    st.write("Model:", default_model)
    st.caption("Tip: swap to `Qwen/Qwen2.5-7B-Instruct` in secrets if you prefer.")

corpus_text = ""
if files:
    texts = [extract_text(f) for f in files]
    corpus_text = "\n\n".join(texts).strip()

user_input = st.text_area("Ask anything about your material (type in your language):", height=120, placeholder="उदाहरण: 'कृपया इस PDF का सारांश दीजिए'  |  Example: 'Summarize chapter 3 and give practice questions'")
col1, col2, col3 = st.columns(3)
go = col1.button("💬 Answer")
summ = col2.button("📝 Make Summary")
qna = col3.button("❓ Generate Q&A")

# Build index lazily
index = None
chunks = []
if corpus_text:
    chunks = chunk_text(corpus_text)
    index, _ = build_faiss(chunks)

if (go or summ or qna) and user_input.strip():
    # Language auto-detect from user input; if only file text exists and input short, sample from corpus
    sample = user_input if len(user_input.strip()) > 10 else (corpus_text[:400] if corpus_text else user_input)
    lang = detect_lang(sample, "en")
    st.write(f"Detected language: **{lang}**")

    context_blocks = []
    if index:
        # Use top-k chunks for lightweight RAG
        context_blocks = top_k(chunks, index, user_input, k=6)

    with st.spinner("Thinking…"):
        if summ:
            output = ask_llm(user_input, lang, context_blocks, task="summary")
        elif qna:
            output = ask_llm(user_input, lang, context_blocks, task="qna")
        else:
            output = ask_llm(user_input, lang, context_blocks, task="answer")

    st.markdown("### 🧠 Sahayak")
    st.write(output)

    if context_blocks:
        with st.expander("Show context used"):
            for i, c in enumerate(context_blocks, 1):
                st.markdown(f"**Chunk {i}:**\n\n{c[:1200]}{'…' if len(c)>1200 else ''}")
