from pyspark.sql import SparkSession, DataFrame
from social_media_engagement_analytics_pipeline.src.helpers.paths import raw_data_path, csv_output_data_path, parquet_data_path
from pyspark.sql.functions import (
    unix_timestamp,
    col,
    initcap,
    trim,
    upper,
    when,
    rlike,
    regexp_replace,
    try_to_timestamp,
    date_format,
    from_unixtime,
    coalesce,
)
from pyspark.errors.exceptions.captured import AnalysisException
from pathlib import Path


spark = (
    SparkSession.builder.appName("SocialMediaPhase3OptimizationAndOutput")
    .master("local[*]")
    .getOrCreate()
)

engagement_path = str(raw_data_path / "engagement.csv")
posts_path = str(raw_data_path / "posts.csv")
users_path = str(raw_data_path / "users.csv")


engag_df = spark.read.csv(engagement_path, header=True, inferSchema=True).cache()
posts_df = spark.read.csv(posts_path, header=True, inferSchema=True).cache()
users_df = spark.read.csv(users_path, header=True, inferSchema=True).cache()


users_relevant_columns = (
    "user_id username country account_type followers_count join_date".split()
)
users_nulls = "creator_user_id username".split()


users_df = (
    users_df.select(users_relevant_columns)
    .dropDuplicates()
    .withColumnRenamed("user_id", "creator_user_id")
    .withColumn("account_type", trim(col("account_type")))
    .dropna(subset=users_nulls)
    .withColumn(
        "followers_count",
        when(
            col("followers_count").rlike(r"^\D*$") | col("followers_count").isNull(), 0
        ).otherwise(col("followers_count").cast("int")),
    )
)

engagement_relevant_columns = (
    "engagement_id post_id engagement_type engagement_value user_id timestamp".split()
)
engagement_nulls = "engagement_id post_id engagement_type".split()

engag_df = (  # Todo timestamp needs to be corrected
    engag_df.select(engagement_relevant_columns)
    .dropDuplicates()
    .dropna(subset=engagement_nulls)
    .withColumn(
        "engagement_score",
        when(upper(trim(col("engagement_type"))) == "LIKE", 1)
        .when(upper(trim(col("engagement_type"))) == "COMMENT", 2)
        .when(upper(trim(col("engagement_type"))) == "SHARE", 3)
        .otherwise(0),
    )
    .withColumn("engagement_type", upper(trim(col("engagement_type"))))
    .withColumn(
    "engagement_value",
    when(col("engagement_value") == "N/A", 0)
    .when(col("engagement_value") == "one", 1)
    .when(col("engagement_value").rlike(r"^\D*$") | col("engagement_value").isNull(), 0)
    .otherwise(col("engagement_value").cast("int"))
)
    .withColumn("post_id", regexp_replace(col("post_id"), r"^P1", "P100"))
)


post_relevant_columns = (
    "post_id user_id category post_type content_length created_at region".split()
)
post_nulls = "post_id user_id category".split()

posts_df = (
    posts_df.select(post_relevant_columns)
    .dropna(subset=post_nulls)
    .dropDuplicates()
    .withColumn("category", upper(trim(col("category"))))
    .withColumn("post_type", upper(trim(col("post_type"))))
    .withColumn("region", upper(trim(col("region"))))
    .withColumn(
        "content_length",
        when(
            col("content_length").rlike(r"^\D*$") | col("content_length").isNull(), 0
        ).otherwise(col("content_length").cast("int")),
    )
)


post_engagement_df = posts_df.join(engag_df.drop("user_id"), on="post_id", how="inner")


full_social_media_df = post_engagement_df.join(
    users_df, post_engagement_df.user_id == users_df.creator_user_id, how="left"
)


filtered_social_media_df = full_social_media_df.filter(col("engagement_score") > 0)
filtered_social_media_df = filtered_social_media_df.cache()


category_engagement_df = (
    filtered_social_media_df.groupBy("category")
    .agg({"engagement_score": "sum"})
    .withColumnRenamed("sum(engagement_score)", "total_engagement_score")
)

creator_engagement_df = (
    filtered_social_media_df.groupBy("creator_user_id", "username")
    .agg({"engagement_score": "sum"})
    .withColumnRenamed("sum(engagement_score)", "creator_total_engagement")
)

region_engagement_df = filtered_social_media_df.groupBy("region").agg(
    {"engagement_score": "sum"}
).withColumnRenamed("sum(engagement_score)", "region_total_engagement")

print("Filtered DataFrame partitions:", filtered_social_media_df.rdd.getNumPartitions())
print("Category summary partitions:", category_engagement_df.rdd.getNumPartitions())
print("Creator summary partitions:", creator_engagement_df.rdd.getNumPartitions())
print("Region summary partitions:", region_engagement_df.rdd.getNumPartitions())

category_engagement_repartitioned_df = category_engagement_df.repartition(2)
creator_engagement_repartitioned_df = creator_engagement_df.repartition(2)
region_engagement_repartitioned_df = region_engagement_df.repartition(2)

category_engagement_single_file_df = category_engagement_df.coalesce(1)
region_engagement_single_file_df = region_engagement_df.coalesce(1)

category_engagement_single_file_df.write.mode("overwrite").csv(str(csv_output_data_path/"category_engagement_summary"), header=True)

creator_engagement_repartitioned_df.write.mode("overwrite").csv(
    str(csv_output_data_path/"creator_engagement_summary"),
    header=True
)

region_engagement_single_file_df.write.mode("overwrite").csv(
    str(csv_output_data_path/ "region_engagement_summary"),
    header=True
)

category_engagement_repartitioned_df.write.mode("overwrite").parquet(
    str(parquet_data_path/"category_engagement_summary")
)

creator_engagement_repartitioned_df.write.mode("overwrite").parquet(
     str(parquet_data_path/"creator_engagement_summary")
)

region_engagement_repartitioned_df.write.mode("overwrite").parquet(
    str(parquet_data_path/"region_engagement_summary")
)

parquet_check_df = spark.read.parquet(str(parquet_data_path/"category_engagement_summary"))
parquet_check_df.show(truncate=False)
parquet_check_df.printSchema()

final_reporting_df = creator_engagement_df.select(
    "creator_user_id",
    "username",
    "creator_total_engagement" )


final_reporting_df.show()