import pandas as pd

df = pd.read_csv("Data/Raw/shl_raw.csv")

print("Before cleaning:", len(df))

# Remove duplicates
df = df.drop_duplicates(subset=["url"])

# Remove empty names
df = df[df["name"].notna()]
df = df[df["name"] != ""]

# Remove empty descriptions
df = df[df["description"].notna()]
df = df[df["description"] != ""]

print("After cleaning:", len(df))

df.to_csv("Data/Processed/shl_clean.csv", index=False)

print("Saved cleaned file to Data/Processed/shl_clean.csv")