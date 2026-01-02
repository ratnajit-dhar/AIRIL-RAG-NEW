# rag_openrouter_requests.py
# RAG (LangChain FAISS) + OpenRouter via requests (no streaming)
# - Takes a string query
# - Retrieves top-k chunks from FAISS (LangChain)
# - Sends prompt + retrieved context to OpenRouter chat/completions
# - Saves query + context + answer into a new .txt file

import os
import json
import requests
from pathlib import Path
from datetime import datetime

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document


# -----------------------------
# Config
# -----------------------------
FAISS_DIR = Path("store/faiss_index")

OUT_DIR = Path("outputs_rag")
OUT_DIR.mkdir(parents=True, exist_ok=True)

EMBED_MODEL = "l3cube-pune/bengali-sentence-similarity-sbert"
TOP_K = 5

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = "google/gemma-3n-e2b-it:free"

# Put your OpenRouter key here OR set env var OPENROUTER_API_KEY
OPENROUTER_API_KEY = ""

# Optional headers for OpenRouter rankings
YOUR_SITE_URL = "<YOUR_SITE_URL>"
YOUR_SITE_NAME = "<YOUR_SITE_NAME>"

MAX_CHARS_PER_CHUNK = 1800  # keep prompt reasonable


# -----------------------------
# Helpers
# -----------------------------
def next_outfile() -> Path:
    existing = sorted(OUT_DIR.glob("rag_*.txt"))
    n = 1
    if existing:
        try:
            n = int(existing[-1].stem.split("_")[1]) + 1
        except Exception:
            n = len(existing) + 1
    return OUT_DIR / f"rag_{n:03d}.txt"


def format_context(docs: list[Document]) -> str:
    blocks = []
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", None)
        where = f"{src}" + (f" | page={page}" if page is not None else "")
        text = (d.page_content or "").strip()[:MAX_CHARS_PER_CHUNK]
        blocks.append(f"[{i}] {where}\n{text}")
    return "\n\n" + ("\n" + "-" * 90 + "\n\n").join(blocks)


def build_bangla_prompt(question: str, context: str) -> str:
    return f"""
Context:
{context}

প্রশ্ন:
{question}

উত্তর:
""".strip()



def save_txt(path: Path, question: str, docs: list[Document], answer: str):
    with path.open("w", encoding="utf-8") as f:
        f.write(f"তারিখ/সময়: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("প্রশ্ন:\n" + question.strip() + "\n\n")
        f.write("=" * 90 + "\nপ্রাসঙ্গিক তথ্য (Context):\n" + "=" * 90 + "\n")
        f.write(format_context(docs) + "\n\n")
        f.write("=" * 90 + "\nউত্তর:\n" + "=" * 90 + "\n")
        f.write((answer or "").strip() + "\n")


def call_openrouter(prompt: str) -> str:
    if not OPENROUTER_API_KEY or OPENROUTER_API_KEY.startswith("<"):
        raise RuntimeError("Set OPENROUTER_API_KEY (env var or replace <OPENROUTER_API_KEY> in this file).")

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    if YOUR_SITE_URL and not YOUR_SITE_URL.startswith("<"):
        headers["HTTP-Referer"] = YOUR_SITE_URL
    if YOUR_SITE_NAME and not YOUR_SITE_NAME.startswith("<"):
        headers["X-Title"] = YOUR_SITE_NAME

    # ✅ Put the "system" instructions into the user content
    user_content = (
        "নির্দেশনা: তোমাকে কিছু কনটেক্সট এবং তার উপর একটি প্রশ্ন করা হয়েছে। উত্তর দাও। \n"
        + prompt
    )

    payload = {
        "model": OPENROUTER_MODEL,
        "messages": [
            {"role": "user", "content": user_content}
        ],
        "temperature": 0.2,
        "max_tokens": 5000,
    }

    resp = requests.post(
        url=OPENROUTER_URL,
        headers=headers,
        data=json.dumps(payload),
        timeout=120,
    )

    if resp.status_code != 200:
        raise RuntimeError(f"OpenRouter error {resp.status_code}: {resp.text}")

    data = resp.json()
    return data["choices"][0]["message"]["content"]



# -----------------------------
# Main
# -----------------------------
def main():
    # ✅ Put your query here
    question = "বিজ্ঞান ইউনিটের ভর্তি পরীক্ষা কত তারিখ কয়টায় অনুষ্ঠিত হবে?"

    if not FAISS_DIR.exists():
        raise FileNotFoundError(f"FAISS index not found at {FAISS_DIR}. Run build_index.py first.")

    # 1) Load vectorstore + retrieve context
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vectordb = FAISS.load_local(
        str(FAISS_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    retriever = vectordb.as_retriever(search_kwargs={"k": TOP_K})
    docs = retriever.invoke(question)

    # 2) Build prompt and call OpenRouter
    context = format_context(docs)
    prompt = build_bangla_prompt(question, context)
    answer = call_openrouter(prompt)

    # 3) Save result
    outpath = next_outfile()
    save_txt(outpath, question, docs, answer)

    print(f"✅ Retrieved {len(docs)} chunks")
    print(f"✅ Saved: {outpath.resolve()}")
    print("\n--- Answer preview ---\n")
    print(answer)


if __name__ == "__main__":
    main()
