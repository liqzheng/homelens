import argparse
import os
import time

import chromadb
import pandas as pd

PROCESSED_DIR = os.path.join("data", "processed")
CHROMA_DIR = "chroma_store"
COLLECTION_NAME = "listings"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

# bge models work best when the *question* (not the passage) starts with this instruction
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


# ---------- Part 1: load passages ----------
def load_passages(limit=None):
    path = os.path.join(PROCESSED_DIR, "passages.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run scripts/clean_and_chunk.py first.")
    df = pd.read_csv(path, dtype={"passage_id": str, "listing_id": str})
    if limit:
        df = df.head(limit)                       # small test run, e.g. --limit 500
    print(f"loaded {len(df)} passages")
    return df


# ---------- Part 2: metadata for filtering ----------
def to_metadata(row):
    # ChromaDB metadata values must be str / int / float / bool (no NaN),
    # so missing numbers become -1 and missing text becomes "".
    def num(x):
        return -1.0 if pd.isna(x) else float(x)

    return {
        "listing_id": row["listing_id"],
        "section": row["section"],
        "url": row["url"],
        "title": "" if pd.isna(row["title"]) else str(row["title"]),
        "city": "" if pd.isna(row["city"]) else str(row["city"]),
        "room_type": "" if pd.isna(row["room_type"]) else str(row["room_type"]),
        "accommodates": num(row["accommodates"]),
        "bedrooms": num(row["bedrooms"]),
        "price": num(row["price"]),
        "passage": row["passage"],
    }


# ---------- Part 3: embed and store ----------
def build_index(df, model, batch_size=1000):
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Start from an empty collection so re-running never creates duplicates
    if COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION_NAME)
    collection = client.create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    for start in range(0, len(df), batch_size):
        batch = df.iloc[start:start + batch_size]
        texts = batch["text"].tolist()
        vectors = model.encode(texts, batch_size=64, normalize_embeddings=True)
        collection.add(
            ids=batch["passage_id"].tolist(),
            embeddings=vectors.tolist(),
            documents=texts,
            metadatas=[to_metadata(r) for _, r in batch.iterrows()],
        )
        print(f"  stored {min(start + batch_size, len(df))} / {len(df)}")
    return collection


# ---------- Part 4: quick check ----------
def sanity_check(collection, model, question="private room near BART with free parking"):
    q_vec = model.encode([QUERY_INSTRUCTION + question], normalize_embeddings=True)
    res = collection.query(query_embeddings=q_vec.tolist(), n_results=3)
    print(f'\nTest question: "{question}"')
    for meta, dist in zip(res["metadatas"][0], res["distances"][0]):
        print(f"  similarity {1 - dist:.3f} | {meta['title']} | {meta['city']} | {meta['url']}")


# ---------- Run everything ----------
def main():
    parser = argparse.ArgumentParser(description="Embed passages into ChromaDB")
    parser.add_argument("--limit", type=int, default=None, help="only embed the first N passages (for testing)")
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer   # slow import, so load it only when needed

    df = load_passages(args.limit)
    print(f"loading embedding model {EMBED_MODEL} ...")

    # Use CPU: the Mac GPU backend (MPS) crashes on macOS 14.3 with this PyTorch version
        # NVIDIA GPU ("cuda") on GCP, otherwise CPU.
    # We skip the Mac GPU ("mps") because it crashes on macOS 14.3 with this PyTorch version.
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"using device: {device}")
    model = SentenceTransformer(EMBED_MODEL, device=device)

    
    t0 = time.time()
    collection = build_index(df, model)
    print(f"done: {collection.count()} passages in {time.time() - t0:.0f} seconds -> {CHROMA_DIR}/")

    sanity_check(collection, model)


if __name__ == "__main__":
    main()