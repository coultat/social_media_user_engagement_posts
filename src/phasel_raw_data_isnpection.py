from pyspark.sql import SparkSession, DataFrame
from social_media_engagement_analytics_pipeline.src.helpers.paths import raw_data_path
from pyspark.sql.functions import length, col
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


def show_df(df) -> None:
    df.show(5, truncate=False)
    df.printSchema()
    print("-" * 75)


def show_column_names(df) -> None:
    df.columns


def get_amount_rows(df) -> None:
    df.count()


def get_relevant_columns(df: DataFrame, relevant_cols: list[str]) -> DataFrame:
    return df.select(relevant_cols)


def filter_small_subset(df: DataFrame) -> None:
    return df.filter("region == 'Latin America'")


def add_simple_derived_column(df: DataFrame) -> DataFrame:
    result = df.withColumn("category_name", length(col("category")))
    return result


def main():
    spark = get_spark_session()
    engagement_file_path = str(raw_data_path / "engagement.csv")
    posts_file_path = str(raw_data_path / "posts.csv")
    users_file_path = str(raw_data_path / "users.csv")
    engagement_df = get_df_from_csv(engagement_file_path, spark)
    users_df = get_df_from_csv(users_file_path, spark)
    posts_df = get_df_from_csv(posts_file_path, spark)
    relevant_post_cols = "post_id user_id category post_type created_at region".split()
    post_df = get_relevant_columns(posts_df, relevant_post_cols)
    result = filter_small_subset(post_df)

    # Task 3  — Add a Simple Derived Column
    post_derived = add_simple_derived_column(posts_df)

    spark.stop()


if __name__ == "__main__":
    main()
