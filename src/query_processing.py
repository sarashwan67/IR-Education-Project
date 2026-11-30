import math
from pyspark.sql import SparkSession
from pyspark.sql.functions import col
import ast
import os
import csv
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable


spark = SparkSession.builder \
    .appName("Member5_PhraseAndSimilarity") \
    .master("local[*]") \
    .getOrCreate()

pos_df = spark.read.csv('output/positional_index.csv', header=True, inferSchema=False)


def parse_postings(row):
    term = row['term']
    postings_str = row['postings']
    try:
        postings_list = ast.literal_eval(postings_str)
        for item in postings_list:
            doc_id = item['doc_id']
            for pos in item['positions']:
                yield (term, doc_id, pos)
    except:
        pass

flat_pos_rdd = pos_df.rdd.flatMap(parse_postings)
flat_pos_df = flat_pos_rdd.toDF(["term", "doc_id", "position"])

idf_df = spark.read.csv('output/df_idf_matrix.csv', header=True, inferSchema=True)
idf_dict = dict(idf_df.select("term", "idf").collect())

norm_df = spark.read.csv('output/normalized_tfidf_matrix.csv', header=True, inferSchema=True)

def get_phrase_matches_spark(phrase):
    tokens = phrase.lower().split()
    term1, term2 = tokens[0], tokens[1]
    
    df1 = flat_pos_df.filter(col("term") == term1).select("doc_id", col("position").alias("pos1"))
    df2 = flat_pos_df.filter(col("term") == term2).select("doc_id", col("position").alias("pos2"))
    
    joined = df1.join(df2, on="doc_id")
    matches = joined.filter(col("pos2") == col("pos1") + 1)
    
    results = matches.collect()
    matched_docs = {}
    for row in results:
        doc = row['doc_id']
        pos = row['pos1']
        if doc not in matched_docs:
            matched_docs[doc] = []
        matched_docs[doc].append(pos)
        
    for doc in matched_docs:
        matched_docs[doc] = sorted(matched_docs[doc])
        
    return matched_docs



def compute_similarity_spark(phrase, matched_docs):
    tokens = phrase.lower().split()
    
    query_tfidf = {t: 1.0 * idf_dict.get(t, 0) for t in tokens}
    q_length = math.sqrt(sum(val**2 for val in query_tfidf.values()))
  
    if q_length == 0:
        print("Warning: Query has zero TF-IDF length.")
        return 0, {}, {}

    norm_q_weights = {
        t: val / q_length
        for t, val in query_tfidf.items()
    }
    
    norm_dict = {}
    norm_rows = norm_df.collect()
    doc_cols = [c for c in norm_df.columns if c != 'term']
    
    for row in norm_rows:
        term = row['term']
        for doc in doc_cols:
            weight = row[doc]
            if weight > 0:
                if doc not in norm_dict:
                    norm_dict[doc] = {}
                norm_dict[doc][term] = weight
                
    broadcast_norm = spark.sparkContext.broadcast(norm_dict)
    broadcast_q_weights = spark.sparkContext.broadcast(norm_q_weights)
    
    matched_rdd = spark.sparkContext.parallelize(list(matched_docs.keys()))



    def calc_dot_product(doc_id):
        b_norm = broadcast_norm.value
        b_q = broadcast_q_weights.value
        doc_vec = b_norm.get(doc_id, {})
        
        score = sum(b_q[t] * doc_vec.get(t, 0.0) for t in tokens)
        return (doc_id, round(score, 4))
        
    similarity_rdd = matched_rdd.map(calc_dot_product)
    return q_length, norm_q_weights, similarity_rdd.collect()




def run_query(phrase):
    tokens = phrase.lower().split()
    phrase_len = len(tokens)
    
    print(f"\n{'='*40}")
    print(f"Phrase Query: '{phrase}'")
    print(f"{'='*40}")
    
    matches = get_phrase_matches_spark(phrase)
    
    print(f"\nPhrase query: \"{phrase}\"")
    print(f"{'Matched document':<20} | {'Starting positions':<20} | {'Phrase token ranges'}")
    print("-" * 65)
    
    for doc in sorted(matches.keys()):
        positions = matches[doc]
        
        pos_str = ", ".join(map(str, positions))
        
        ranges = [f"{p}-{p + phrase_len - 1}" for p in positions]
        range_str = ", ".join(ranges)
        
        print(f"{doc:<20} | {pos_str:<20} | {range_str}")


    q_len, norm_q, sims = compute_similarity_spark(phrase, matches)
    
    print(f"\nQuery vector length = {q_len:.6f}\n")
    
    print(f"{'Query term':<15} | {'Weighted TF':<12} | {'Query TF-IDF':<15} | {'Normalized query weight'}")
    print("-" * 75)
    for t in tokens:
        weighted_tf = 1.0
        q_tfidf = weighted_tf * idf_dict.get(t, 0)
        norm_weight = q_tfidf / q_len
        print(f"{t:<15} | {weighted_tf:<12.4f} | {q_tfidf:<15.4f} | {norm_weight:.4f}")
        
    print("\n")
    
    print(f"{'Matched document':<20} | {'Similarity'}")
    print("-" * 35)
    
    ranking = sorted(sims, key=lambda x: x[1], reverse=True)
    for doc, score in ranking:
        print(f"{doc:<20} | {score:.4f}")
        
    print("\n")
    
    ranking_str = " > ".join([doc for doc, score in ranking])
    print(f"Ranking (highest similarity first): {ranking_str}")
    print("="*50)



def run_term_query(term):
    term = term.lower()
    print(f"\n{'='*40}")
    print(f"Term Query: '{term}'")
    print(f"{'='*40}")

    idf_val = idf_dict.get(term, 0)
    if idf_val == 0:
        print(f"Term '{term}' not found in the collection.")
        return

    weighted_tf = 1.0
    query_tfidf = weighted_tf * idf_val
    q_length = query_tfidf  
    norm_q_weight = 1.0     

    print(f"Query vector length = {q_length:.6f}\n")
    print(f"{'Query term':<15} | {'Weighted TF':<12} | {'Query TF-IDF':<15} | {'Normalized query weight'}")
    print("-" * 75)
    print(f"{term:<15} | {weighted_tf:<12.4f} | {query_tfidf:<15.4f} | {norm_q_weight:.4f}")

    term_row = norm_df.filter(col("term") == term).collect()

    print("\n")
    print(f"{'Matched document':<20} | {'Similarity'}")
    print("-" * 35)

    if not term_row:
        print("No documents found.")
        return

    row = term_row[0]
    doc_cols = [c for c in norm_df.columns if c != 'term']

    similarities = []
    for doc in doc_cols:
        score = row[doc]
        if score > 0:
            similarities.append((doc, round(score, 4)))

    ranking = sorted(similarities, key=lambda x: x[1], reverse=True)
    for doc, score in ranking:
        print(f"{doc:<20} | {score:.4f}")

    ranking_str = " > ".join([doc for doc, score in ranking])
    print(f"\nRanking (highest similarity first): {ranking_str}")
    print("="*50)




def save_results_to_csv(filename, results_data):
    with open(f'output/{filename}', mode='w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(["Query Type", "Query Phrase", "Document", "Similarity Score", "Rank"])
        
        for item in results_data:
            writer.writerow(item)



if __name__ == "__main__":
    all_results = []

    phrase_queries = ["online learning", "student assessment"]

    for q in phrase_queries:
        print(f"\nProcessing phrase query: {q}")

        matches = get_phrase_matches_spark(q)

        if not matches:
            print(f"No documents found for phrase: '{q}'")
            continue

        run_query(q)

        q_len, norm_q, sims = compute_similarity_spark(q, matches)

        if q_len == 0 or not sims:
            print(f"Cannot calculate similarity for: '{q}'")
            continue

        ranking = sorted(sims, key=lambda x: x[1], reverse=True)

        for rank, (doc, score) in enumerate(ranking, 1):
            all_results.append(["Phrase", q, doc, score, rank])

    term_to_search = "online"

    print(f"\nProcessing term query: {term_to_search}")

    run_term_query(term_to_search)

    term_row = norm_df.filter(
        col("term") == term_to_search
    ).collect()

    if term_row:
        row = term_row[0]
        doc_cols = [c for c in norm_df.columns if c != 'term']

        sims = []

        for doc in doc_cols:
            score = row[doc]

            if score > 0:
                sims.append((doc, round(score, 4)))

        ranking = sorted(sims, key=lambda x: x[1], reverse=True)

        for rank, (doc, score) in enumerate(ranking, 1):
            all_results.append(["Term", term_to_search, doc, score, rank])
    else:
        print(f"Term '{term_to_search}' was not found in the dataset.")

    save_results_to_csv('query_results.csv', all_results)

    spark.stop()
    print("\nSpark Session stopped.")
