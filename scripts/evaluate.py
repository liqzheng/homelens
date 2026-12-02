import argparse
import csv
import os
import re
import sys
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

from retriever import Retriever, parse_query  # noqa: E402

OUT_DIR = "eval"

# Each test question with the filters we expect the regex parser to find
TESTS = [
    ("quiet private room in Oakland under $150 near BART",
     {"city": "Oakland", "max_price": 150.0, "room_type": "Private room"}),
    ("2 bedroom place in San Francisco for 4 people with parking",
     {"city": "San Francisco", "min_bedrooms": 2.0, "min_guests": 4.0}),
    ("entire home in San Jose with a backyard, good for a family",
     {"city": "San Jose", "room_type": "Entire home/apt"}),
    ("pet friendly room in Palo Alto with a desk for remote work",
     {"city": "Palo Alto"}),
    ("cheap studio in SF",
     {"city": "San Francisco"}),
    ("private room in Mountain View under $100",
     {"city": "Mountain View", "max_price": 100.0, "room_type": "Private room"}),
    ("entire apartment in Oakland for 6 guests",
     {"city": "Oakland", "room_type": "Entire home/apt", "min_guests": 6.0}),
    ("3 bedroom house in Sunnyvale below $400",
     {"city": "Sunnyvale", "max_price": 400.0, "min_bedrooms": 3.0}),
    ("place near the beach in Half Moon Bay",
     {"city": "Half Moon Bay"}),
    ("room with free parking near Caltrain under $120",
     {"max_price": 120.0}),
    ("shared room in San Francisco",
     {"city": "San Francisco", "room_type": "Shared room"}),
    ("quiet place to work remotely with fast wifi",
     {}),
    ("Redwood City entire home sleeps 5",
     {"city": "Redwood City", "room_type": "Entire home/apt", "min_guests": 5.0}),
    ("private room with a private bathroom in Berkeley",
     {"room_type": "Private room"}),
    ("listing with a hot tub in Santa Clara",
     {"city": "Santa Clara"}),
    ("family friendly 2br in Daly City",
     {"city": "Daly City", "min_bedrooms": 2.0}),
    ("room near Stanford University under $200",
     {"max_price": 200.0}),
    ("entire home in Cupertino for 4 people under $300",
     {"city": "Cupertino", "room_type": "Entire home/apt", "min_guests": 4.0, "max_price": 300.0}),
    ("private room in Burlingame near SFO airport",
     {"city": "Burlingame", "room_type": "Private room"}),
    ("hotel room in downtown San Jose",
     {"city": "San Jose", "room_type": "Hotel room"}),
]


def meets_filters(r, filters):
    """Check that one retrieved listing satisfies every hard filter."""
    if "city" in filters and r["city"] != filters["city"]:
        return False
    if "room_type" in filters and r["room_type"] != filters["room_type"]:
        return False
    if "max_price" in filters and not (0 <= r["price"] <= filters["max_price"]):
        return False
    if "min_bedrooms" in filters and not (r["bedrooms"] >= filters["min_bedrooms"]):
        return False
    if "min_guests" in filters and not (r["accommodates"] >= filters["min_guests"]):
        return False
    return True


def check_citations(answer, n_sources):
    """Return (number of citations, True if every cited number exists)."""
    nums = [int(n) for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer)
            for n in re.split(r"\s*,\s*", group)]
    valid = all(1 <= n <= n_sources for n in nums)
    return len(nums), valid


def ask_llm(question, results):
    import ollama
    from app import SYSTEM_PROMPT, build_context, LLM_MODEL
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Listings:\n{build_context(results)}\n\nQuestion: {question}"},
    ]
    res = ollama.chat(model=LLM_MODEL, messages=messages, options={"temperature": 0.1})
    return res["message"]["content"]


def main():
    parser = argparse.ArgumentParser(description="Evaluate HomeLens on a fixed set of questions")
    parser.add_argument("--no-llm", action="store_true", help="only test retrieval (fast)")
    args = parser.parse_args()

    print("loading retriever ...")
    retriever = Retriever()
    rows = []

    for i, (question, expected) in enumerate(TESTS, start=1):
        t0 = time.time()
        filters, results = retriever.search(question)
        t_search = time.time() - t0

        row = {
            "id": i,
            "question": question,
            "expected_filters": expected,
            "parsed_filters": filters,
            "filters_correct": filters == expected,
            "n_results": len(results),
            "all_results_meet_filters": all(meets_filters(r, filters) for r in results),
            "unique_listings": len({r["listing_id"] for r in results}) == len(results),
            "search_seconds": round(t_search, 2),
            "top_titles": " || ".join(r["title"] for r in results),
            "top_urls": " ".join(r["url"] for r in results),
        }

        if not args.no_llm and results:
            t1 = time.time()
            answer = ask_llm(question, results)
            row["llm_seconds"] = round(time.time() - t1, 1)
            row["answer"] = answer
            n_cites, valid = check_citations(answer, len(results))
            row["n_citations"] = n_cites
            row["citations_valid"] = valid
            row["grounded_manual"] = ""  # fill in by hand: yes / partly / no

        rows.append(row)
        print(f"[{i:2d}] filters {'OK ' if row['filters_correct'] else 'BAD'} | "
              f"{row['n_results']} results | {row['search_seconds']}s | {question}")

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "results.csv")
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False, quoting=csv.QUOTE_NONNUMERIC)

    print("\n===== summary =====")
    print(f"questions:                     {len(df)}")
    print(f"filters parsed correctly:      {df['filters_correct'].sum()} / {len(df)}")
    print(f"all results meet the filters:  {df['all_results_meet_filters'].sum()} / {len(df)}")
    print(f"no duplicate listings:         {df['unique_listings'].sum()} / {len(df)}")
    print(f"avg search time:               {df['search_seconds'].mean():.2f}s")
    if "llm_seconds" in df:
        print(f"avg answer time:               {df['llm_seconds'].mean():.1f}s")
        print(f"answers with a citation:       {(df['n_citations'] > 0).sum()} / {len(df)}")
        print(f"all citation numbers valid:    {df['citations_valid'].sum()} / {len(df)}")
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()