# HomeLens: Grounded Search for Bay Area Rentals

HomeLens is a retrieval-augmented generation (RAG) assistant for Bay Area short-term rental listings.
Ask a question in plain English, and a local Llama 3 answers using only real listings,
with clickable citations to each listing and the exact passage it used.

Course project for CS 6120 (Natural Language Processing), Northeastern University, by Liqiong (Ella) Zheng.

**Live demo:** http://35.185.103.91:8501 (available on presentation day)

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline (run once)"]
        A[Inside Airbnb CSVs] --> B[fetch_listings.py]
        B --> C[clean_and_chunk.py<br/>clean, 120-word passages]
        C --> D[embed_to_chroma.py<br/>bge-small embeddings]
        D --> E[(ChromaDB)]
        C --> F[(passages.csv)]
    end

    subgraph Online["Online (each question)"]
        Q[User question] --> P[Regex filters<br/>city, price, bedrooms]
        P --> V[Vector search<br/>ChromaDB]
        P --> K[BM25 keyword search]
        E -.-> V
        F -.-> K
        V --> R[RRF fusion + dedupe<br/>top 5 listings]
        K --> R
        R --> L[Llama 3.1 8B<br/>local via Ollama]
        L --> UI[Streamlit answer<br/>with clickable citations]
    end
```

| Step | File |
|---|---|
| Download raw data | `scripts/fetch_listings.py` |
| Clean and split into passages | `scripts/clean_and_chunk.py` |
| Embed passages into ChromaDB | `scripts/embed_to_chroma.py` |
| Hybrid retrieval (regex filters, vector + BM25, RRF, dedupe) | `scripts/retriever.py` |
| Web app and answer generation | `app.py` |
| Evaluation on 20 test questions | `scripts/evaluate.py` |

## Data

- Source: [Inside Airbnb](https://insideairbnb.com/get-the-data/) detailed listings, CC BY 4.0
- Snapshots: San Francisco (2026-09-14), Oakland (2026-09-20), San Mateo County (2026-09-21), Santa Clara County (2026-09-21)
- After cleaning: 19,505 listings and 39,162 passages
- `python scripts/fetch_listings.py` downloads the data. If the original links stop working,
  a backup of the raw files is on [Google Drive](https://drive.google.com/drive/folders/1ujajGA_FMfZetzE0AW0IaxC_soKXh8rG?usp=sharing).
  Put the four `.csv.gz` files in `data/raw/` and continue with `python scripts/clean_and_chunk.py`.

## Run locally

Requires Python 3.12 and [Ollama](https://ollama.com).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Build the data and the index (about 25 minutes on a laptop)
python scripts/fetch_listings.py
python scripts/clean_and_chunk.py
python scripts/embed_to_chroma.py

# Start the LLM and the app
ollama pull llama3.1:8b
streamlit run app.py
```

Open http://localhost:8501.

## Run with Docker

Two containers: `ollama` runs Llama 3, and `app` runs retrieval and the Streamlit UI.
On first start, `start.sh` builds the data and index if they are missing and downloads the model.

**On a server with an NVIDIA GPU** (requires Docker and the NVIDIA Container Toolkit):

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

**On a Mac** (uses the Ollama app installed on the Mac, since Docker cannot use the Mac GPU):

```bash
OLLAMA_HOST=http://host.docker.internal:11434 docker compose up --build --no-deps app
```

Open http://localhost:8501 (or `http://<server-ip>:8501`). Stop with `docker compose down`.

## Evaluation

```bash
python scripts/evaluate.py            # full test with Llama 3
python scripts/evaluate.py --no-llm   # retrieval only, about 1 minute
```

Results on 20 test questions (MacBook Air M3), saved in `eval/results.csv`:

| Check | Result |
|---|---|
| Filters extracted correctly | 20 / 20 |
| All retrieved listings meet the filters | 20 / 20 |
| No duplicate listings in the top 5 | 20 / 20 |
| Answers with at least one citation | 19 / 20 |
| All citation numbers valid | 20 / 20 |
| Average search time | 0.80 s |
| Average answer time | 10.7 s |

## Limitations

- Regex filters only catch patterns like "under $150" or "2 bedroom". Vague words like "cheap" do not become filters.
- The data is a September 2026 snapshot, so prices and availability may have changed.
- The model sometimes slightly overstates a listing, for example "walking distance" when the listing only says "near".