import os
import sys
import ast
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable


spark = SparkSession.builder.appName("EducationISR").master("local[*]").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

# Reading Positional index file
index_df = spark.read.csv(
    "./output/positional_index.csv", header=True, inferSchema=False
)

print("POSITIONAL INDEX")
index_df.show(100, truncate=False)

# Term Frequency

tf_results = []
for row in index_df.collect():
    term = row["term"]
    postings_list = ast.literal_eval(row["postings"])

    for posting in postings_list:
        doc_id = posting["doc_id"]
        positions = posting["positions"]
        tf = len(positions)
        tf_results.append((term, doc_id, tf))

columns = ["term", "doc_id", "raw_tf"]
tf_df = spark.createDataFrame(tf_results, columns)

tf_matrix = tf_df.groupBy("term").pivot("doc_id").sum("raw_tf")
tf_matrix = tf_matrix.fillna(0)
# Dynamically detect document columns
doc_columns = [c for c in tf_matrix.columns if c != "term"]

# Get actual document count
num_of_docs = len(doc_columns)

tf_matrix = tf_matrix.orderBy("term")

print("RAW TERM FREQUENCY MATRIX")
tf_matrix.show(100, truncate=False)

tf_matrix.toPandas().to_csv("./output/tf_matrix.csv", index=False)

# Document Frequency

df_idf_matrix = tf_matrix.select(
    "term",
    sum(F.when(F.col(column) != 0, 1).otherwise(0) for column in doc_columns).alias(
        "df"
    ),
)
df_idf_matrix = df_idf_matrix.orderBy("term")

print("DOCUMENT FREQUENCY")
df_idf_matrix.show(100, truncate=False)

# Inverse Document Frequency

df_idf_matrix = df_idf_matrix.withColumn(
    "idf",
    F.when(
        F.col("df") > 0,
        F.round(F.log10(F.lit(num_of_docs) / F.col("df")), 4)
    ).otherwise(0)
)

print("DOCUMENT FREQUENCY AND INVERSE DOCUMENT FREQUENCY")
df_idf_matrix.show(100, truncate=False)

df_idf_matrix.toPandas().to_csv("./output/df_idf_matrix.csv", index=False)

spark.stop()
