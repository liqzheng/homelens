# HomeLens

A RAG-based search assistant for San Francisco Bay Area rental listings.
Users can search listings in plain English and get answers with clickable citations
to the original listings.

CS 6120 Natural Language Processing, Northeastern University — Liqiong (Ella) Zheng







## Data

Source: Inside Airbnb (https://insideairbnb.com/get-the-data/), CC BY 4.0.
Snapshots used: San Francisco (2026-09-14), Oakland (2026-09-20),
San Mateo County (2026-09-21), Santa Clara County (2026-09-21).

Run `python scripts/fetch_listings.py` to download the data.
If the original links are no longer available, a backup copy of the raw files is here:
https://drive.google.com/drive/folders/1ujajGA_FMfZetzE0AW0IaxC_soKXh8rG?usp=sharing
Put the four files into `data/raw/` and continue with `python scripts/clean_and_chunk.py`.