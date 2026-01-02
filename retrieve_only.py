# retrieve_only.py
from pathlib import Path
from datetime import datetime

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

# -----------------------------
# Config
# -----------------------------
FAISS_DIR = Path("store/faiss_index")
OUT_DIR = Path("outputs_retrieval")
OUT_DIR.mkdir(parents=True, exist_ok=True)

EMBED_MODEL = "l3cube-pune/bengali-sentence-similarity-sbert"

TOP_K = 5
MAX_CHARS = 2000  # truncate long chunks in output


# -----------------------------
# Helpers
# -----------------------------
def next_outfile() -> Path:
    existing = sorted(OUT_DIR.glob("retrieval_*.txt"))
    n = 1
    if existing:
        try:
            n = int(existing[-1].stem.split("_")[1]) + 1
        except Exception:
            n = len(existing) + 1
    return OUT_DIR / f"retrieval_{n:03d}.txt"


def save_retrieval(path: Path, query: str, docs: list[Document]):
    with path.open("w", encoding="utf-8") as f:
        f.write(f"তারিখ/সময়: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("Query:\n")
        f.write(query.strip() + "\n\n")

        f.write("=" * 90 + "\n")
        f.write("Retrieved Context (Top chunks):\n")
        f.write("=" * 90 + "\n\n")

        if not docs:
            f.write("(কোনো প্রাসঙ্গিক তথ্য পাওয়া যায়নি)\n")
            return

        for i, d in enumerate(docs, 1):
            source = d.metadata.get("source", "unknown")
            page = d.metadata.get("page", None)

            loc = source
            if page is not None:
                loc += f" | page={page}"

            f.write(f"[{i}] {loc}\n")
            f.write("-" * 90 + "\n")

            text = (d.page_content or "").strip()
            f.write(text[:MAX_CHARS] + "\n")
            if len(text) > MAX_CHARS:
                f.write("... (truncated)\n")

            f.write("\n")


# -----------------------------
# Main
# -----------------------------
def main():
    # ✅ Put your query here
    query = "বিজ্ঞান অনুষদে ভর্তি হতে কোন কোন বিষয়ে কী কী যোগ্যতা দরকার?"

    if not FAISS_DIR.exists():
        raise FileNotFoundError(f"FAISS index not found at: {FAISS_DIR}. Run build_index.py first.")

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    vectordb = FAISS.load_local(
        str(FAISS_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )

    retriever = vectordb.as_retriever(search_kwargs={"k": TOP_K})

    # ✅ New LangChain way (Runnable interface)
    docs = retriever.invoke(query)

    outpath = next_outfile()
    save_retrieval(outpath, query, docs)

    print(f"✅ Retrieved {len(docs)} chunks")
    print(f"💾 Saved to: {outpath.resolve()}")


if __name__ == "__main__":
    main()
