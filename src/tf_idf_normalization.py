import pandas as pd
import numpy as np
from pathlib import Path

# Get project folders
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "output"

# Read the existing matrices
tf = pd.read_csv(OUTPUT_DIR / "tf_matrix.csv")
df_idf = pd.read_csv(OUTPUT_DIR / "df_idf_matrix.csv")

# Document columns
doc_columns = [f"d{i}" for i in range(1, 11)]

# Check input structure
assert "term" in tf.columns, "term column is missing from TF matrix"
assert "term" in df_idf.columns, "term column is missing from DF-IDF matrix"
assert "idf" in df_idf.columns, "idf column is missing from DF-IDF matrix"

for doc in doc_columns:
    assert doc in tf.columns, f"{doc} is missing from TF matrix"

# Merge TF with IDF
merged = tf.merge(
    df_idf[["term", "idf"]],
    on="term",
    how="inner"
)

# 1. Calculate Weighted TF
weighted_tf = merged[["term"]].copy()

for doc in doc_columns:
    weighted_tf[doc] = np.where(
        merged[doc] > 0,
        1 + np.log10(merged[doc].clip(lower=1)),
        0
    )

# 2. Calculate TF-IDF
tfidf = weighted_tf[["term"]].copy()

for doc in doc_columns:
    tfidf[doc] = weighted_tf[doc] * merged["idf"]

# 3. Calculate document vector lengths
vector_lengths = []

for doc in doc_columns:
    length = np.sqrt((tfidf[doc] ** 2).sum())
    vector_lengths.append({
        "document": doc,
        "vector_length": length
    })

vector_lengths_df = pd.DataFrame(vector_lengths)

# 4. Calculate normalized TF-IDF
normalized_tfidf = tfidf[["term"]].copy()

for doc in doc_columns:
    length = vector_lengths_df.loc[
        vector_lengths_df["document"] == doc,
        "vector_length"
    ].iloc[0]

    if length > 0:
        normalized_tfidf[doc] = tfidf[doc] / length
    else:
        normalized_tfidf[doc] = 0

# Save all output files
weighted_tf.round(4).to_csv(
    OUTPUT_DIR / "weighted_tf_matrix.csv", index=False
)

tfidf.round(4).to_csv(
    OUTPUT_DIR / "tfidf_matrix.csv", index=False
)

vector_lengths_df.round(4).to_csv(
    OUTPUT_DIR / "document_vector_lengths.csv", index=False
)

normalized_tfidf.round(4).to_csv(
    OUTPUT_DIR / "normalized_tfidf_matrix.csv", index=False
)
