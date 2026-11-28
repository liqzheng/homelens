import glob

import pandas as pd

# Row and column counts for each downloaded file
for p in sorted(glob.glob("data/raw/*.csv.gz")):
    df = pd.read_csv(p, low_memory=False)
    print(p, df.shape)

# Look at one region in detail
df = pd.read_csv("data/raw/oakland_listings.csv.gz", low_memory=False)

# Share of missing values in key columns (0.25 = 25% missing)
print(df[["description", "price", "bedrooms", "neighbourhood_cleansed"]].isna().mean().round(2))

# What the raw price values look like
print(df["price"].head(5).tolist())

# First 300 characters of one description (to spot HTML tags)
print(df["description"].dropna().iloc[0][:300])