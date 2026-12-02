#!/bin/sh
set -e

# Build the data and the index only if they are missing
if [ ! -f data/processed/passages.csv ]; then
    python scripts/fetch_listings.py
    python scripts/clean_and_chunk.py
fi
if [ ! -f chroma_store/chroma.sqlite3 ]; then
    python scripts/embed_to_chroma.py
fi

# Wait for Ollama, then make sure the model is downloaded
python - <<'EOF'
import os, time, ollama
model = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")
for _ in range(60):
    try:
        ollama.list()
        break
    except Exception:
        print("waiting for ollama ...")
        time.sleep(2)
print(f"checking model {model} (first download is about 5 GB) ...")
ollama.pull(model)
print("loading the model into memory ...")
ollama.chat(model=model, keep_alive=-1, options={"num_predict": 5},
            messages=[{"role": "user", "content": "Warm-up. " * 300 + "Reply with OK."}])
EOF

exec streamlit run app.py --server.address=0.0.0.0 --server.port=8501