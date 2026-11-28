import os
import requests

RAW_DIR = os.path.join("data", "raw")

# Inside Airbnb snapshots (CC BY 4.0), September 2026
URLS = {
    "san-francisco": "https://data.insideairbnb.com/united-states/ca/san-francisco/2026-09-14/data/listings.csv.gz",
    "oakland": "https://data.insideairbnb.com/united-states/ca/oakland/2026-09-20/data/listings.csv.gz",
    "san-mateo-county": "https://data.insideairbnb.com/united-states/ca/san-mateo-county/2026-09-21/data/listings.csv.gz",
    "santa-clara-county": "https://data.insideairbnb.com/united-states/ca/santa-clara-county/2026-09-21/data/listings.csv.gz",
}


def download_file(url, dest):
    # Skip files that were already downloaded
    if os.path.exists(dest):
        print(f"already exists, skipping: {dest}")
        return

    # Stream the response so the whole file is never held in memory
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()  # stop with an error on 404/500 instead of saving an error page
        with open(dest, "wb") as f:  # "wb" = write binary (.gz is a compressed binary file)
            for chunk in r.iter_content(chunk_size=1024 * 1024):  # 1 MB at a time
                f.write(chunk)
    print(f"saved {dest}")


def main():
    # Create data/raw if it does not exist yet
    os.makedirs(RAW_DIR, exist_ok=True)

    for region, url in URLS.items():
        dest = os.path.join(RAW_DIR, f"{region}_listings.csv.gz")
        print(f"downloading {region} ...")
        download_file(url, dest)

    print("all downloads finished")


if __name__ == "__main__":
    main()