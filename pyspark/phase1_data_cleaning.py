from pyspark.sql import SparkSession

from pyspark.sql.functions import (
    col,
    trim,
    when,
    count,
    sum,
    isnan
)

from pyspark.sql.types import (
    StructType,
    StructField,
    IntegerType,
    StringType
)

spark = SparkSession.builder \
    .appName("IPL_Data_Analysis") \
    .master("local[*]") \
    .getOrCreate()

print("Spark Session Created Successfully")

schema = StructType([
    StructField("match_id", IntegerType(), True),
    StructField("inning", IntegerType(), True),
    StructField("batting_team", StringType(), True),
    StructField("bowling_team", StringType(), True),
    StructField("over", IntegerType(), True),
    StructField("ball", IntegerType(), True),
    StructField("batter", StringType(), True),
    StructField("bowler", StringType(), True),
    StructField("non_striker", StringType(), True),
    StructField("batsman_runs", IntegerType(), True),
    StructField("extra_runs", IntegerType(), True),
    StructField("total_runs", IntegerType(), True),
    StructField("extras_type", StringType(), True),
    StructField("is_wicket", IntegerType(), True),
    StructField("player_dismissed", StringType(), True),
    StructField("dismissal_kind", StringType(), True),
    StructField("fielder", StringType(), True)
])

df = spark.read \
    .format("csv") \
    .option("header", "true") \
    .option("mode", "PERMISSIVE") \
    .schema(schema) \
    .load("../dataset/deliveries.csv")

print("Original Dataset")
df.show(5, truncate=False)

# STEP 4: Dataset Information

print("Total Records:", df.count())
print("Total Columns:", len(df.columns))

df.printSchema()

# STEP 5: Check Missing Values

missing_values = df.select([
    sum(when(col(c).isNull(), 1).otherwise(0)).alias(c)
    for c in df.columns
])

print("Missing Values:")
missing_values.show()

# STEP 6: Remove Duplicates

df = df.dropDuplicates()

print("Duplicates Removed")

# STEP 7: Validate Run Calculations

invalid_runs = df.filter(
    col("total_runs") !=
    (col("batsman_runs") + col("extra_runs"))
)

print("Invalid Run Records:", invalid_runs.count())

# STEP 8: Validate Wickets

invalid_wickets = df.filter(
    ~col("is_wicket").isin(0, 1)
)

print("Invalid Wicket Records:", invalid_wickets.count())

# STEP 9: Handle Missing Extras Type

df = df.withColumn(
    "extras_type",
    when(
        col("extras_type").isNull(),
        "none"
    ).otherwise(col("extras_type"))
)

# STEP 10: Remove Unwanted Spaces

string_columns = [
    "batting_team",
    "bowling_team",
    "batter",
    "bowler",
    "non_striker",
    "extras_type",
    "player_dismissed",
    "dismissal_kind",
    "fielder"
]

for c in string_columns:
    df = df.withColumn(c, trim(col(c)))

# STEP 11: Final Validation

print("Final Dataset Records:", df.count())

print("Final Dataset Columns:", len(df.columns))

print("Final Missing Values:")

df.select([
    sum(when(col(c).isNull(), 1).otherwise(0)).alias(c)
    for c in df.columns
]).show()

# STEP 12: Save Cleaned Dataset

df.write \
    .mode("overwrite") \
    .parquet("../output/cleaned_deliveries")

print("Phase 1 Completed Successfully!")

spark.stop()

