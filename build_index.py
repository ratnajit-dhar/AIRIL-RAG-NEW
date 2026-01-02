# build_index.py
from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# -----------------------------
# Config
# -----------------------------
DOCS_DIR = Path("data/docs")          # put your PDFs here
FAISS_DIR = Path("store/faiss_index") # will be created

EMBED_MODEL = "l3cube-pune/bengali-sentence-similarity-sbert"

CHUNK_SIZE = 2000
CHUNK_OVERLAP = 300


# -----------------------------
# Load PDFs
# -----------------------------
def load_all_pdfs(folder: Path):
    docs = []
    pdfs = sorted(folder.rglob("*.pdf"))
    for pdf_path in pdfs:
        loader = PyMuPDFLoader(str(pdf_path))
        # each page becomes a Document with metadata like {"source": "...", "page": N}
        docs.extend(loader.load())
    return docs


def main():
    if not DOCS_DIR.exists():
        raise FileNotFoundError(f"Missing folder: {DOCS_DIR}. Create it and add PDFs.")

    raw_docs = load_all_pdfs(DOCS_DIR)
    if not raw_docs:
        print(f"❌ No PDFs found in: {DOCS_DIR}")
        return

    # 1) Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "।", ".", " ", ""],  # helps Bangla + general text
    )
    chunks = splitter.split_documents(raw_docs)

    # 2) Embeddings (free / local)
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    # 3) Build FAISS vectorstore and save
    vectordb = FAISS.from_documents(chunks, embeddings)
    FAISS_DIR.parent.mkdir(parents=True, exist_ok=True)
    vectordb.save_local(str(FAISS_DIR))

    # 4) Sanity logs
    print("✅ Index build complete")
    print(f"PDF pages loaded : {len(raw_docs)}")
    print(f"Chunks created   : {len(chunks)}")
    print(f"Saved to         : {FAISS_DIR.resolve()}")
    print("\nTip: next run a quick retrieval check (query script) to verify chunks look sane.")


if __name__ == "__main__":
    main()
