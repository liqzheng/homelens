import os
import re
import sys

import chromadb
import pandas as pd
from rank_bm25 import BM25Okapi

PROCESSED_DIR = os.path.join("data", "processed")
CHROMA_DIR = "chroma_store"
COLLECTION_NAME = "listings"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

CANDIDATES = 30   # how many results each search method returns before fusion
RRF_K = 60        # constant from the original RRF paper (Cormack et al., 2009)

ROOM_TYPES = {
    "private room": "Private room",
    "shared room": "Shared room",
    "hotel room": "Hotel room",
    "entire": "Entire home/apt",
}
CITY_ALIASES = {"sf": "San Francisco"}


def tokenize(text):
    # Lowercase words and numbers only, used by BM25
    return re.findall(r"[a-z0-9]+", str(text).lower())


def parse_query(question, cities):
    """Pull hard constraints out of the question with regex."""
    q = question.lower()
    filters = {}

    # City: check the longest names first so "South San Francisco" wins over "San Francisco"
    for city in sorted(cities, key=len, reverse=True):
        if re.search(r"\b" + re.escape(city.lower()) + r"\b", q):
            filters["city"] = city
            break
    if "city" not in filters:
        for alias, city in CITY_ALIASES.items():
            if re.search(r"\b" + alias + r"\b", q):
                filters["city"] = city

    # Max price: "under $150", "below 200", "less than $99", "max $120"
    m = re.search(r"(?:under|below|less than|max|maximum|up to|<)\s*\$?\s*(\d[\d,]*)", q)
    
    if m:
        filters["max_price"] = float(m.group(1).replace(",", ""))
        

    # Bedrooms: "2 bedroom", "3 bedrooms", "2br", "2 bed"
    m = re.search(r"(\d+)\s*-?\s*(?:bedrooms?|br|beds?)\b", q)
    if m:
        filters["min_bedrooms"] = float(m.group(1))

    # Guests: "for 4 people", "4 guests", "sleeps 6"
    m = re.search(r"(\d+)\s*(?:people|persons|guests|adults)\b", q) or re.search(r"sleeps\s*(\d+)", q)
    if m:
        filters["min_guests"] = float(m.group(1))

    # Room type
    for phrase, room_type in ROOM_TYPES.items():
        if phrase in q:
            filters["room_type"] = room_type
            break

    return filters


def build_where(filters):
    """Turn parsed filters into a Chroma metadata filter."""
    conditions = []
    if "city" in filters:
        conditions.append({"city": filters["city"]})
    if "room_type" in filters:
        conditions.append({"room_type": filters["room_type"]})
    if "max_price" in filters:
        conditions.append({"price": {"$lte": filters["max_price"]}})
        conditions.append({"price": {"$gt": 0}})  # skip missing (-1) and $0 prices
    if "min_bedrooms" in filters:
        conditions.append({"bedrooms": {"$gte": filters["min_bedrooms"]}})
    if "min_guests" in filters:
        conditions.append({"accommodates": {"$gte": filters["min_guests"]}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def filter_frame(df, filters):
    """Apply the same filters to the passages table (used for BM25)."""
    mask = pd.Series(True, index=df.index)
    if "city" in filters:
        mask &= df["city"] == filters["city"]
    if "room_type" in filters:
        mask &= df["room_type"] == filters["room_type"]
        
    if "max_price" in filters:
        mask &= (df["price"] > 0) & (df["price"] <= filters["max_price"])
    if "min_bedrooms" in filters:
        mask &= df["bedrooms"] >= filters["min_bedrooms"]
    if "min_guests" in filters:
        mask &= df["accommodates"] >= filters["min_guests"]
    return mask


def rrf_fuse(ranked_lists, k=RRF_K):
    """Reciprocal Rank Fusion: score = sum of 1 / (k + rank) over all lists."""
    scores = {}
    for ranked in ranked_lists:
        for rank, pid in enumerate(ranked, start=1):
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


class Retriever:
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        import torch

        path = os.path.join(PROCESSED_DIR, "passages.csv")
        self.df = pd.read_csv(path, dtype={"passage_id": str, "listing_id": str})
        self.df = self.df.set_index("passage_id", drop=False)
        self.cities = self.df["city"].dropna().unique().tolist()

        # BM25 index over the same text that was embedded
        self.bm25 = BM25Okapi([tokenize(t) for t in self.df["text"]])

        client = chromadb.PersistentClient(path=CHROMA_DIR)
        self.collection = client.get_collection(COLLECTION_NAME)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(EMBED_MODEL, device=device)

    def dense_search(self, question, where):
        q_vec = self.model.encode([QUERY_INSTRUCTION + question], normalize_embeddings=True)
        res = self.collection.query(query_embeddings=q_vec.tolist(), n_results=CANDIDATES, where=where)
        return res["ids"][0]

    def bm25_search(self, question, filters):
        scores = self.bm25.get_scores(tokenize(question))
        ranked = pd.Series(scores, index=self.df.index)[filter_frame(self.df, filters)]
        ranked = ranked[ranked > 0].sort_values(ascending=False)
        return ranked.head(CANDIDATES).index.tolist()

    def search(self, question, top_k=5):
        filters = parse_query(question, self.cities)
        dense_ids = self.dense_search(question, build_where(filters))
        bm25_ids = self.bm25_search(question, filters)
        fused = rrf_fuse([dense_ids, bm25_ids])

        # Keep only the best passage per listing
        results, seen = [], set()
        for pid in fused:
            row = self.df.loc[pid]
            if row["listing_id"] in seen:
                continue
            seen.add(row["listing_id"])
            results.append({
                "passage_id": pid,
                "listing_id": row["listing_id"],
                "title": row["title"],
                "url": row["url"],
                "city": row["city"],
                "room_type": row["room_type"],
                "bedrooms": row["bedrooms"],
                "accommodates": row["accommodates"],
                "price": row["price"],
                "section": row["section"],
                "passage": row["passage"],
                "text": row["text"],
            })
            if len(results) == top_k:
                break
        return filters, results


def main():
    question = " ".join(sys.argv[1:]) or "quiet private room in Oakland under $150 near BART"
    print("loading retriever ...")
    retriever = Retriever()
    filters, results = retriever.search(question)
    print(f'\nQuestion: "{question}"')
    print(f"Filters: {filters}\n")
    for i, r in enumerate(results, start=1):
        price = "n/a" if r["price"] < 0 or pd.isna(r["price"]) else f"${r['price']:.0f}"
        print(f"[{i}] {r['title']} | {r['city']} | {r['room_type']} | {price} | {r['url']}")
        print(f"    {r['passage'][:120]}...")


if __name__ == "__main__":
    main()