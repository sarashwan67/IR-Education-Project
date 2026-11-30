
import ast
import math
import pandas as pd
from pathlib import Path

# 1. Get Project Folders
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "output"

# 2. Read Input Files
positional_index = pd.read_csv(
    OUTPUT_DIR / "positional_index.csv"
)

idf_df = pd.read_csv(
    OUTPUT_DIR / "df_idf_matrix.csv"
)

normalized_tfidf = pd.read_csv(
    OUTPUT_DIR / "normalized_tfidf_matrix.csv"
)

# 3. Validate Input Files
assert "term" in positional_index.columns
assert "postings" in positional_index.columns

assert "term" in idf_df.columns
assert "idf" in idf_df.columns

doc_columns = [f"d{i}" for i in range(1, 11)]

for doc in doc_columns:
    assert doc in normalized_tfidf.columns, (
        f"{doc} is missing from normalized TF-IDF matrix"
    )

# 4. Build Positional Dictionary
positional_dict = {}

for _, row in positional_index.iterrows():

    term = row["term"]

    postings = ast.literal_eval(row["postings"])

    positional_dict[term] = {}

    for posting in postings:

        doc_id = posting["doc_id"]

        positions = posting["positions"]

        positional_dict[term][doc_id] = positions

# 5. Load IDF Values
idf_dict = dict(
    zip(idf_df["term"], idf_df["idf"])
)

# 6. Load Normalized Document Vectors
document_vectors = {}

for _, row in normalized_tfidf.iterrows():

    term = row["term"]

    for doc in doc_columns:

        weight = float(row[doc])

        if doc not in document_vectors:
            document_vectors[doc] = {}

        document_vectors[doc][term] = weight

# 7. Phrase Matching Function
def get_phrase_matches(phrase):

    tokens = phrase.lower().split()

    if len(tokens) != 2:
        raise ValueError("This function supports two-word phrases only.")

    term1, term2 = tokens

    if term1 not in positional_dict:
        return set()

    if term2 not in positional_dict:
        return set()

    docs1 = positional_dict[term1]

    docs2 = positional_dict[term2]

    matching_docs = set()

    common_docs = set(docs1.keys()) & set(docs2.keys())

    for doc in common_docs:

        positions1 = docs1[doc]

        positions2 = set(docs2[doc])

        for position in positions1:

            if position + 1 in positions2:

                matching_docs.add(doc)

                break

    return matching_docs

# 8. Calculate Similarity Scores
def calculate_similarity(matched_docs, query_terms):

    query_weights = {}

    for term in query_terms:

        query_weights[term] = float(idf_dict.get(term, 0))

    query_length = math.sqrt(
        sum(weight ** 2 for weight in query_weights.values())
    )

    if query_length == 0:
        return []

    normalized_query = {
        term: weight / query_length
        for term, weight in query_weights.items()
    }

    similarity_results = []

    for doc in matched_docs:

        doc_vector = document_vectors.get(doc, {})

        score = sum(
            normalized_query[term] * doc_vector.get(term, 0)
            for term in query_terms
        )

        similarity_results.append(
            (doc, round(score, 4))
        )

    similarity_results.sort(
        key=lambda item: (
            -item[1],
            int(item[0][1:])
        )
    )

    return similarity_results

# 9. Execute Boolean Queries
def run_boolean_queries():

    all_results = []

    # Query 1: AND
    phrase1 = "online learning"

    phrase2 = "student assessment"

    online_learning_docs = get_phrase_matches(phrase1)

    student_assessment_docs = get_phrase_matches(phrase2)

    and_results = (
        online_learning_docs & student_assessment_docs
    )

    and_query = "online learning AND student assessment"

    and_terms = [
        "online",
        "learning",
        "student",
        "assessment"
    ]

    and_ranking = calculate_similarity(
        and_results,
        and_terms
    )

    print("\n" + "=" * 55)
    print("BOOLEAN QUERY 1: AND")
    print("=" * 55)

    print("Query:", and_query)

    print("Matching Documents:", sorted(
        and_results,
        key=lambda doc: int(doc[1:])
    ))

    print("\nSimilarity Ranking:")

    for rank, (doc, score) in enumerate(and_ranking, 1):

        print(f"{rank}. {doc} - Similarity: {score}")

        all_results.append([
            "AND",
            and_query,
            doc,
            score,
            rank
        ])

    # Query 2: AND NOT
    and_not_results = (
        online_learning_docs - student_assessment_docs
    )

    and_not_query = (
        "online learning AND NOT student assessment"
    )

    # Only positive query terms are used for similarity
    and_not_terms = [
        "online",
        "learning"
    ]

    and_not_ranking = calculate_similarity(
        and_not_results,
        and_not_terms
    )

    print("\n" + "=" * 55)
    print("BOOLEAN QUERY 2: AND NOT")
    print("=" * 55)

    print("Query:", and_not_query)

    print("Matching Documents:", sorted(
        and_not_results,
        key=lambda doc: int(doc[1:])
    ))

    print("\nSimilarity Ranking:")

    for rank, (doc, score) in enumerate(and_not_ranking, 1):

        print(f"{rank}. {doc} - Similarity: {score}")

        all_results.append([
            "AND NOT",
            and_not_query,
            doc,
            score,
            rank
        ])

    # Save Results
    results_df = pd.DataFrame(
        all_results,
        columns=[
            "Query Type",
            "Query",
            "Document",
            "Similarity Score",
            "Rank"
        ]
    )

    results_df.to_csv(
        OUTPUT_DIR / "boolean_query_results.csv",
        index=False
    )

    print("\n" + "=" * 55)
    print("BOOLEAN QUERY PROCESSING COMPLETED")
    print("=" * 55)

    print("Results saved successfully!")

    print(
        "Output file:",
        OUTPUT_DIR / "boolean_query_results.csv"
    )

# 10. Main Program
if __name__ == "__main__":

    run_boolean_queries()
