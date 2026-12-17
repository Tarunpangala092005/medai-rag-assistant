"""
Section III-B of the paper: chunk the curated corpus at paragraph-level
boundaries, embed each chunk with a local HuggingFace embedding model,
and index the vectors in FAISS (IndexFlatL2, via LangChain's FAISS
wrapper) for fast semantic retrieval.

Embeds in small batches with pacing and automatic retry-with-backoff on
429 RESOURCE_EXHAUSTED errors -- this logic is now mostly unused since
switching to a local embedding model (no rate limits), but is left in
place so the script still works unmodified if a hosted embedding API
is swapped back in later.

Also caches each chunk's embedding to disk as it goes (keyed by a hash
of its text), so if a run gets interrupted it can't recover from,
rerunning the script resumes instead of re-embedding chunks already
done.

Usage:
    python ingest/build_vectorstore.py
    python ingest/build_vectorstore.py --batch-size 5 --batch-delay 3
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

load_dotenv()

RAW_DIR = os.getenv("KB_RAW_DIR", "knowledge_base/raw_text")
INDEX_DIR = os.getenv("FAISS_INDEX_DIR", "knowledge_base/faiss_index")
EMBED_MODEL = "BAAI/bge-base-en-v1.5"
embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
CACHE_PATH = os.path.join(INDEX_DIR, ".embedding_cache.json")


def clean_text(text: str) -> str:
    """Normalize: strip markup remnants, collapse whitespace, lowercase
    is NOT applied here (keep case for readability in citations); we
    just clean formatting noise as the paper describes."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def paragraph_chunks(text: str, title: str, source: str):
    """Split on blank lines (paragraph boundaries), as in the paper."""
    paras = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 40]
    docs = []
    for i, p in enumerate(paras):
        docs.append(
            Document(
                page_content=p,
                metadata={"title": title, "source": source, "chunk_id": i},
            )
        )
    return docs


def load_corpus(raw_dir: str):
    all_docs = []
    files = [f for f in os.listdir(raw_dir) if f.endswith(".txt")]
    if not files:
        print(f"No .txt files found in {raw_dir}. Run the scraper first, "
              f"or use the bundled demo corpus.")
        sys.exit(1)

    for fname in files:
        path = os.path.join(raw_dir, fname)
        with open(path, encoding="utf-8") as f:
            raw = f.read()

        title_match = re.search(r"TITLE:\s*(.+)", raw)
        source_match = re.search(r"SOURCE_URL:\s*(.+)", raw)
        title = title_match.group(1).strip() if title_match else fname
        source = source_match.group(1).strip() if source_match else "unknown"

        body = re.sub(r"TITLE:.*\n", "", raw)
        body = re.sub(r"SOURCE_URL:.*\n", "", body)
        body = clean_text(body)

        docs = paragraph_chunks(body, title, source)
        all_docs.extend(docs)
        print(f"{fname}: {len(docs)} chunks")

    return all_docs


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_cache() -> dict:
    if os.path.isfile(CACHE_PATH):
        try:
            with open(CACHE_PATH, encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def _save_cache(cache: dict):
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f)


def embed_all(embeddings, texts: list, batch_size: int, batch_delay: float,
               max_retries: int, base_backoff: float) -> list:
    """Embeds all texts in small batches with pacing between batches and
    exponential backoff retry on rate-limit (429) errors. Uses an
    on-disk cache so a crashed/interrupted run can resume without
    re-embedding (and re-spending quota on) chunks already done."""
    cache = _load_cache()
    vectors = [None] * len(texts)
    to_embed_idx = []

    for i, text in enumerate(texts):
        h = _text_hash(text)
        if h in cache:
            vectors[i] = cache[h]
        else:
            to_embed_idx.append(i)

    if not to_embed_idx:
        print("All chunks already embedded in cache -- nothing new to embed.")
        return vectors

    print(f"{len(texts) - len(to_embed_idx)} chunks already cached, "
          f"{len(to_embed_idx)} left to embed.")

    for batch_start in range(0, len(to_embed_idx), batch_size):
        batch_positions = to_embed_idx[batch_start: batch_start + batch_size]
        batch_texts = [texts[i] for i in batch_positions]

        for attempt in range(max_retries):
            try:
                batch_vectors = embeddings.embed_documents(batch_texts)
                break
            except Exception as e:
                msg = str(e)
                is_rate_limit = "429" in msg or "RESOURCE_EXHAUSTED" in msg
                if is_rate_limit and attempt < max_retries - 1:
                    wait = base_backoff * (2 ** attempt)
                    print(f"  rate limited, waiting {wait:.0f}s before retry "
                          f"({attempt + 1}/{max_retries}) ...")
                    time.sleep(wait)
                else:
                    print(f"  failed on this batch ({'rate limit, out of retries' if is_rate_limit else 'error'}: {msg})")
                    print(f"  progress so far is saved in the cache -- rerun the "
                          f"script to resume from here instead of starting over.")
                    _save_cache(cache)
                    raise
        else:
            raise RuntimeError("unreachable")

        for pos, vec in zip(batch_positions, batch_vectors):
            vectors[pos] = vec
            cache[_text_hash(texts[pos])] = vec

        done = batch_start + len(batch_positions)
        print(f"  embedded {done}/{len(to_embed_idx)} new chunks")
        _save_cache(cache)  # save after every batch, not just at the end

        if batch_start + batch_size < len(to_embed_idx):
            time.sleep(batch_delay)

    return vectors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=10,
                         help="how many chunks to embed per API call")
    parser.add_argument("--batch-delay", type=float, default=2.0,
                         help="seconds to pause between batches")
    parser.add_argument("--max-retries", type=int, default=5,
                         help="retries per batch on rate-limit errors")
    parser.add_argument("--base-backoff", type=float, default=15.0,
                         help="seconds to wait before the first retry "
                              "(doubles each subsequent retry)")
    args = parser.parse_args()

    print(f"Loading corpus from {RAW_DIR} ...")
    docs = load_corpus(RAW_DIR)
    print(f"Total chunks: {len(docs)}")

    print(f"Embedding with {EMBED_MODEL} (batch size {args.batch_size}, "
          f"{args.batch_delay}s between batches) ...")
    # embeddings is the module-level HuggingFaceEmbeddings instance created above;
    # no API key or client construction needed for a local model.

    texts = [d.page_content for d in docs]
    vectors = embed_all(embeddings, texts, args.batch_size, args.batch_delay,
                         args.max_retries, args.base_backoff)

    print("Building FAISS index from embedded chunks ...")
    text_embedding_pairs = list(zip(texts, vectors))
    metadatas = [d.metadata for d in docs]
    vectorstore = FAISS.from_embeddings(text_embedding_pairs, embeddings, metadatas=metadatas)

    os.makedirs(INDEX_DIR, exist_ok=True)
    vectorstore.save_local(INDEX_DIR)
    print(f"Saved FAISS index to {INDEX_DIR}")


if __name__ == "__main__":
    main()