import math
from pyspark.sql import SparkSession
from pyspark.sql.functions import col
import ast
import os
import csv

os.environ['PYSPARK_PYTHON'] = r'C:\Users\lenovo\AppData\Local\Programs\Python\Python310\python.exe'
os.environ['PYSPARK_DRIVER_PYTHON'] = r'C:\Users\lenovo\AppData\Local\Programs\Python\Python310\python.exe'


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
    norm_q_weights = {t: val / q_length for t, val in query_tfidf.items()}
    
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
    print(f"\n{'='*40}")
    print(f"Phrase Query: '{phrase}'")
    print(f"{'='*40}")
    
    matches = get_phrase_matches_spark(phrase)
    print(f"Matched Documents: {list(matches.keys())}")
    print(f"Starting Positions: {matches}")
    
    q_len, norm_q, sims = compute_similarity_spark(phrase, matches)
    
    print(f"Query Vector Length: {round(q_len, 6)}")
    print(f"Normalized Query Weights: {norm_q}")
    
    print("Similarity & Ranking:")
    ranking = sorted(sims, key=lambda x: x[1], reverse=True)
    for doc, score in ranking:
        print(f"  {doc}: {score}")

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
        print(f"\n{'='*40}")
        print(f"Phrase Query: '{q}'")
        print(f"{'='*40}")
        
        matches = get_phrase_matches_spark(q)
        print(f"Matched Documents: {list(matches.keys())}")
        print(f"Starting Positions: {matches}")
        
        q_len, norm_q, sims = compute_similarity_spark(q, matches)
        print(f"Query Vector Length: {round(q_len, 6)}")
        print(f"Normalized Query Weights: {norm_q}")
        
        print("Similarity & Ranking:")
        ranking = sorted(sims, key=lambda x: x[1], reverse=True)
        for rank, (doc, score) in enumerate(ranking, 1):
            print(f"  {rank}. {doc}: {score}")
            all_results.append(["Phrase", q, doc, score, rank])

    save_results_to_csv('query_results.csv', all_results)
    
    spark.stop()
