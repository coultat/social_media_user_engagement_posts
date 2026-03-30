from pyspark.sql import SparkSession, DataFrame
from social_media_engagement_analytics_pipeline.src.helpers.paths import raw_data_path
from pyspark.sql.functions import col, initcap, trim, upper, when, rlike
from pyspark.errors.exceptions.captured import AnalysisException
from pathlib import Path


def get_spark_session() -> SparkSession:
    try:
        return (
            SparkSession.builder.appName("SocialMediaPhase1RawDataInspection")
            .master("local[*]")
            .getOrCreate()
        )
    except Exception as e:
        print("Problems during the creation of the Session")
        print(e.args)


def get_df_from_csv(
    file_path: Path, spark: SparkSession, header: bool = True, inferSchema: bool = True
) -> DataFrame:
    try:
        return spark.read.csv(file_path, header=header, inferSchema=inferSchema)
    except AnalysisException:
        print(f"Path for {file_path} was not found")


def get_relevant_columns(df: DataFrame, relevant_cols: list[str]) -> DataFrame:
    return df.select(relevant_cols)


def rename_column(df, col_name, new_col_name) -> DataFrame:
    return df.withColumnRenamed(col_name, new_col_name)


def cast_col_int(df, col_name) -> DataFrame:
    regex_no_digits = r"^\D*$"
    return df.withColumn(
        col_name,
        when(
            col(col_name).rlike(regex_no_digits) | col(col_name).isNull(), 0
        ).otherwise(col(col_name).cast("int")),
    )


def drop_invalid_col(df: DataFrame, col_names: list[str]) -> DataFrame:
    return df.dropna(subset=col_names)


def remove_duplicates(df: DataFrame) -> DataFrame:
    return df.dropDuplicates()


def adjusting_columns(df: DataFrame) -> DataFrame:
    return (
        df.withColumn("category", upper(trim(col("category"))))
        .withColumn("post_type", upper(trim(col("post_type"))))
        .withColumn("region", upper(trim(col("region"))))
    )


def main():
    # Step 2 - Start a Spark Session and Load the Raw Files
    spark = get_spark_session()
    posts_path = str(raw_data_path / "posts.csv")
    engagement_path = str(raw_data_path / "engagement.csv")
    users_path = str(raw_data_path / "users.csv")

    posts_df = get_df_from_csv(posts_path, spark)
    engagement_df = get_df_from_csv(engagement_path, spark)
    users_df = get_df_from_csv(users_path, spark)

    # Step 3 — Select Relevant Columns
    post_relevant_columns = (
        "post_id user_id category post_type content_length created_at region".split()
    )
    engagement_relevant_columns = "engagement_id post_id engagement_type engagement_value user_id timestamp".split()
    users_relevant_columns = (
        "user_id username country account_type followers_count join_date".split()
    )

    posts_df = get_relevant_columns(posts_df, post_relevant_columns)
    engagement_df = get_relevant_columns(engagement_df, engagement_relevant_columns)
    users_df = get_relevant_columns(users_df, users_relevant_columns)

    # Step 4 — Rename Columns for Clarity
    users_df = rename_column(users_df, "user_id", "creator_user_id")

    # Step 5 — Cast Data Types Where Needed
    users_df = cast_col_int(users_df, "followers_count")
    posts_df = cast_col_int(posts_df, "content_length")
    engagement_df = cast_col_int(engagement_df, "engagement_value")

    # Step 6 - Remove empty post_id
    post_nulls = "post_id user_id category".split()
    engagement_nulls = "engagement_id post_id engagement_type".split()
    users_nulls = "creator_user_id username".split()
    posts_df = drop_invalid_col(posts_df, post_nulls)
    engagement_df = drop_invalid_col(engagement_df, engagement_nulls)
    users_df = drop_invalid_col(users_df, users_nulls)

    # Step 7 - Remove Duplicates
    print("Step 7, removing duplicates")
    posts_df = remove_duplicates(posts_df)
    engagement_df = remove_duplicates(engagement_df)
    users_df = remove_duplicates(users_df)

    # Step 8 - Standarizing
    print("Step 8 standarizing")
    posts_df = adjusting_columns(posts_df)

    # Step 9 Create a derived engagement score

    print("Step 9 - Creating engamgenet score")
    engagement_df = engagement_df.withColumn(
        "engagement_score",
        when(upper(trim(col("engagement_type"))) == "LIKE", 1)
        .when(upper(trim(col("engagement_type"))) == "COMMENT", 2)
        .when(upper(trim(col("engagement_type"))) == "SHARE", 3)
        .otherwise(0),
    )

    # Step 10 - Join the datasets
    print("Step 10 - Joining")
    posts_engamgent_df = posts_df.join(
        engagement_df.drop("user_id"), on="post_id", how="inner"
    )

    full_social_media_df = posts_engamgent_df.join(
        users_df, posts_engamgent_df.user_id == users_df.creator_user_id, how="left"
    )

    full_social_media_df.show()


if __name__ == "__main__":
    main()
