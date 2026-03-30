from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, upper, trim, when, udf
from pyspark.sql.types import StringType
from helpers.paths import raw_data_path

spark = (
    SparkSession.builder.appName("SocialMediaPhase2TransformationsAndAnalytics")
    .master("local[*]")
    .getOrCreate()
)


def cast_col_int(df, col_name) -> DataFrame:
    regex_no_digits = r"^\D*$"
    return df.withColumn(
        col_name,
        when(
            col(col_name).rlike(regex_no_digits) | col(col_name).isNull(), 0
        ).otherwise(col(col_name).cast("int")),
    )


posts_path = str(raw_data_path / "posts.csv")
engagement_path = str(raw_data_path / "engagement.csv")
users_path = str(raw_data_path / "users.csv")

posts_df = spark.read.option("header", True).option("inferSchema", True).csv(posts_path)

engagement_df = (
    spark.read.option("header", True).option("inferSchema", True).csv(engagement_path)
)

users_df = spark.read.option("header", True).option("inferSchema", True).csv(users_path)

posts_selected_df = posts_df.select(
    "post_id",
    "user_id",
    "category",
    "post_type",
    "content_length",
    "created_at",
    "region",
)

engagement_selected_df = engagement_df.select(
    "engagement_id",
    "post_id",
    "engagement_type",
    "engagement_value",
    "user_id",
    "timestamp",
)

users_selected_df = users_df.select(
    "user_id", "username", "country", "account_type", "followers_count", "join_date"
)

users_renamed_df = users_selected_df.withColumnRenamed("user_id", "creator_user_id")


engagement_cast_df = cast_col_int(engagement_selected_df, "engagement_value")
users_cast_df = cast_col_int(users_renamed_df, "followers_count")
posts_cast_df = cast_col_int(posts_selected_df, "content_length")

# engagement_selected_df.withColumn(
#     "engagement_value",
#     col("engagement_value").cast("int")
# )

# users_cast_df = users_renamed_df.withColumn(
#     "followers_count",
#     col("followers_count").cast("int")
# )

# posts_cast_df = posts_selected_df.withColumn(
#     "content_length",
#     col("content_length").cast("int")
# )

posts_clean_df = posts_cast_df.dropna(subset=["post_id", "user_id", "category"])
engagement_clean_df = engagement_cast_df.dropna(
    subset=["engagement_id", "post_id", "engagement_type"]
)
users_clean_df = users_cast_df.dropna(subset=["creator_user_id", "username"])

posts_dedup_df = posts_clean_df.dropDuplicates(["post_id"])
engagement_dedup_df = engagement_clean_df.dropDuplicates(["engagement_id"])
users_dedup_df = users_clean_df.dropDuplicates(["creator_user_id"])

posts_standardized_df = (
    posts_dedup_df.withColumn("category", upper(trim(col("category"))))
    .withColumn("post_type", upper(trim(col("post_type"))))
    .withColumn("region", upper(trim(col("region"))))
)

engagement_standardized_df = engagement_dedup_df.withColumn(
    "engagement_type", upper(trim(col("engagement_type")))
)

engagement_scored_df = engagement_standardized_df.withColumn(
    "engagement_score",
    when(col("engagement_type") == "LIKE", 1)
    .when(col("engagement_type") == "COMMENT", 2)
    .when(col("engagement_type") == "SHARE", 3)
    .otherwise(0),
)

print("ANTES DEL JOIN INFERNAL")

posts_standardized_df.show()
print("*" * 65)
engagement_scored_df.show()
posts_engagement_df = posts_standardized_df.join(
    engagement_scored_df, on="post_id", how="inner"
)
posts_engagement_df.show()
print("DESPUÉS DEL JOIN")


full_social_media_df = posts_engagement_df.join(
    users_dedup_df,
    posts_engagement_df.user_id == users_dedup_df.creator_user_id,
    how="left",
)

filtered_social_media_df = full_social_media_df.filter(col("engagement_score") > 0)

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

region_engagement_df = (
    filtered_social_media_df.groupBy("region")
    .agg({"engagement_score": "sum"})
    .withColumnRenamed("sum(engagement_score)", "region_total_engagement")
)

filtered_social_media_df.createOrReplaceTempView("social_media_activity")

top_categories_sql_df = spark.sql("""
    SELECT
        category,
        SUM(engagement_score) AS total_engagement_score,
        COUNT(DISTINCT post_id) AS total_posts
    FROM social_media_activity
    GROUP BY category
    ORDER BY total_engagement_score DESC
""")


def classify_creator_size(followers_count):
    if followers_count is None:
        return "UNKNOWN"
    elif followers_count < 1000:
        return "SMALL"
    elif followers_count < 10000:
        return "MEDIUM"
    else:
        return "LARGE"


classify_creator_size_udf = udf(classify_creator_size, StringType())

creator_classified_df = filtered_social_media_df.withColumn(
    "creator_size", classify_creator_size_udf(col("followers_count"))
)

category_engagement_df.write.mode("overwrite").csv(
    "data/processed/category_engagement_summary", header=True
)

creator_engagement_df.write.mode("overwrite").csv(
    "data/processed/creator_engagement_summary", header=True
)

region_engagement_df.write.mode("overwrite").csv(
    "data/processed/region_engagement_summary", header=True
)

spark.stop()
