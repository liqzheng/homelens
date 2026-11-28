import glob
import html
import json
import os
import re

import numpy as np
import pandas as pd

RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")

KEEP_COLS = ["id", "listing_url", "name", "description", "neighborhood_overview",
             "neighbourhood_cleansed", "room_type", "accommodates", "bedrooms",
             "amenities", "price"]

CHUNK_WORDS = 120     # max words per passage
OVERLAP_WORDS = 30    # words shared by two neighboring passages


# ---------- Part 1: load ----------
def load_raw():
    # Find every downloaded file, e.g. data/raw/oakland_listings.csv.gz
    paths = sorted(glob.glob(os.path.join(RAW_DIR, "*_listings.csv.gz")))
    
    if not paths:
        raise FileNotFoundError("No files in data/raw. Run scripts/fetch_listings.py first.")

    frames = []
    for path in paths:
        df = pd.read_csv(path, low_memory=False)
        df = df[KEEP_COLS].copy()                         # keep only the columns we need
        name = os.path.basename(path)                     # "oakland_listings.csv.gz"
        df["region"] = name.split("_listings")[0]         # "oakland"
        frames.append(df)
        print(f"loaded {len(df)} rows from {name}")
    return pd.concat(frames, ignore_index=True)           # stack 4 tables into one


# ---------- Part 2: small helper functions ----------
def clean_text(text):
    if not isinstance(text, str):                         # NaN -> empty text
        return ""
    text = re.sub(r"<[^>]+>", " ", text)                  # remove HTML tags like <br />
    text = html.unescape(text)                            # &amp; -> &
    return re.sub(r"\s+", " ", text).strip()              # collapse extra spaces


def parse_price(value):
    if not isinstance(value, str):                        # missing price stays missing
        return np.nan
    return float(value.replace("$", "").replace(",", ""))  # "$1,234.00" -> 1234.0


def parse_amenities(value):
    # '["Wifi", "Kitchen"]' (a JSON string) -> "Wifi, Kitchen"
    try:
        items = json.loads(value)
    except (TypeError, ValueError):
        return ""
    return ", ".join(clean_text(a) for a in items)


def to_city(row):
    # SF and Oakland files list neighborhoods, so use the region name as the city.
    # The two county files already list the city name.
    if row["region"] == "san-francisco":
        return "San Francisco"
    if row["region"] == "oakland":
        return "Oakland"
    return row["neighbourhood_cleansed"]


# ---------- Part 3: clean the whole table ----------
def clean_listings(raw):
    df = raw.copy()
    df["id"] = df["id"].astype(str)
    for col in ["name", "description", "neighborhood_overview"]:
        df[col] = df[col].apply(clean_text)
    df["amenities"] = df["amenities"].apply(parse_amenities)
    df["price"] = df["price"].apply(parse_price)
    df["bedrooms"] = pd.to_numeric(df["bedrooms"], errors="coerce")
    df["accommodates"] = pd.to_numeric(df["accommodates"], errors="coerce")
    df["city"] = df.apply(to_city, axis=1)

    before = len(df)
    df = df.drop_duplicates("id")                         # remove repeated listings
    df = df[df["description"].str.len() >= 30]            # remove listings with almost no text
    print(f"kept {len(df)} of {before} listings")
    return df.reset_index(drop=True)


# ---------- Part 4: split each listing into passages ----------
def make_header(row):
    # One summary line added to the top of every passage of this listing
    beds = "bedrooms unknown" if pd.isna(row["bedrooms"]) else f"{int(row['bedrooms'])} bedrooms"
    price = "price not listed" if pd.isna(row["price"]) else f"${row['price']:.0f}/night"
    hood = row["neighbourhood_cleansed"]
    place = row["city"] if hood == row["city"] else f"{hood}, {row['city']}"   # avoid "San Jose, San Jose"
    return f"{row['name']} | {row['room_type']} in {place} | {beds} | sleeps {row['accommodates']} | {price}"


def split_words(text, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    # Cut long text into windows of `size` words; neighbors share `overlap` words
    words = text.split()
    if len(words) <= size:
        return [text] if words else []
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words) - overlap, step)]


def build_passages(listings):
    rows = []
    for _, r in listings.iterrows():
        header = make_header(r)
        sections = [("description", c) for c in split_words(r["description"])]
        sections += [("neighborhood", c) for c in split_words(r["neighborhood_overview"])]
        if r["amenities"]:
            sections.append(("amenities", "Amenities: " + r["amenities"]))

        for i, (section, body) in enumerate(sections):
            rows.append({
                "passage_id": f"{r['id']}_{i}",           # e.g. "12345_0"
                "listing_id": r["id"],
                "section": section,                       # description / neighborhood / amenities
                "passage": body,                          # shown to the user as the citation
                "text": header + "\n" + body,             # what we search and embed
                "url": r["listing_url"],
                "title": r["name"],
                "city": r["city"],
                "room_type": r["room_type"],
                "accommodates": r["accommodates"],
                "bedrooms": r["bedrooms"],
                "price": r["price"],
            })
    return pd.DataFrame(rows)


# ---------- Run everything ----------
def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    listings = clean_listings(load_raw())
    passages = build_passages(listings)

    listings.to_csv(os.path.join(PROCESSED_DIR, "listings_clean.csv"), index=False)
    passages.to_csv(os.path.join(PROCESSED_DIR, "passages.csv"), index=False)
    print(f"listings: {len(listings)} | passages: {len(passages)}")
    print(passages["section"].value_counts())


if __name__ == "__main__":
    main()