from pyspark.sql import SparkSession

from pyspark.sql.functions import (
    col,
    sum,
    count,
    avg,
    max,
    min,
    when,
    round,
    desc,
    asc,
    lit
)

spark = SparkSession.builder \
    .appName("IPL_Phase2_EDA") \
    .master("local[*]") \
    .getOrCreate()

df = spark.read.parquet(
    "../output/cleaned_deliveries"
)

print("Cleaned Dataset Loaded Successfully")

df.show(5)
df.printSchema()

print("Total Records:", df.count())

nullable_columns = [
    "extras_type",
    "player_dismissed",
    "dismissal_kind",
    "fielder"
]

for c in nullable_columns:
    df = df.withColumn(
        c,
        when(
            col(c).isNull() |
            (col(c) == "NA") |
            (col(c) == ""),
            lit(None)
        ).otherwise(col(c))
    )

df = df.withColumn(
    "extras_type",
    when(col("extras_type").isNull(), "none")
    .otherwise(col("extras_type"))
)

# Batsman Performance Analysis
# Analysis 1 – Top 10 run scorers
batsman_runs = df.groupBy("batter") \
    .agg(
        sum("batsman_runs").alias("total_runs")
    ) \
    .orderBy(desc("total_runs"))

batsman_runs.show(10)

# Analysis 2 – Most fours and sixes
boundary_stats = df.groupBy("batter") \
    .agg(
        sum(
            when(col("batsman_runs") == 4, 1)
            .otherwise(0)
        ).alias("total_fours"),

        sum(
            when(col("batsman_runs") == 6, 1)
            .otherwise(0)
        ).alias("total_sixes")
    ) \
    .orderBy(desc("total_sixes"))

boundary_stats.show(10)

# Analysis 3 – Batting strike rate
batsman_stats = df.groupBy("batter") \
    .agg(
        sum("batsman_runs").alias("total_runs"),

        sum(
            when(col("extras_type") != "wides", 1)
            .otherwise(0)
        ).alias("balls_faced")
    )

batsman_stats = batsman_stats.withColumn(
    "strike_rate",
    round(
        col("total_runs") /
        col("balls_faced") * 100,
        2
    )
)

batsman_stats.filter(
    col("balls_faced") >= 100
).orderBy(
    desc("strike_rate")
).show(10)

# Analysis 4 – Batting average
batting_average = df.groupBy("batter") \
    .agg(
        sum("batsman_runs").alias("total_runs"),

        sum(
            when(
                col("player_dismissed") == col("batter"),
                1
            ).otherwise(0)
        ).alias("times_dismissed")
    )

batting_average = batting_average.withColumn(
    "batting_average",
    when(
        col("times_dismissed") > 0,
        round(
            col("total_runs") /
            col("times_dismissed"),
            2
        )
    )
)


batting_average.orderBy(
    desc("batting_average")
).show(10)

# Bowler Performance Analysis
# Analysis 1 – Top 10 wicket takers
credited_dismissals = [
    "bowled",
    "caught",
    "caught and bowled",
    "lbw",
    "stumped",
    "hit wicket"
]

bowler_wickets = df.groupBy("bowler") \
    .agg(
        sum(
            when(
                col("dismissal_kind").isin(
                    credited_dismissals
                ),
                1
            ).otherwise(0)
        ).alias("total_wickets")
    ) \
    .orderBy(desc("total_wickets"))

bowler_wickets.show(10)

# Analysis 2 – Most economical bowlers
bowler_stats = df.groupBy("bowler") \
    .agg(
        sum(
            col("total_runs") -
            when(
                col("extras_type").isin(
                    "byes", "legbyes", "penalty"
                ),
                col("extra_runs")
            ).otherwise(0)
        ).alias("runs_conceded"),

        sum(
            when(
                ~col("extras_type").isin(
                    "wides", "noballs"
                ),
                1
            ).otherwise(0)
        ).alias("legal_balls")
    )

bowler_stats = bowler_stats.withColumn(
    "economy",
    when(
        col("legal_balls") > 0,
        round(
            col("runs_conceded") * 6 /
            col("legal_balls"),
            2
        )
    )
)

bowler_stats.filter(
    col("legal_balls") >= 120
).orderBy(
    asc("economy")
).show(10)

# Analysis 3 – Most dot balls bowled
dot_balls = df.filter(
    col("total_runs") == 0
).groupBy("bowler") \
    .agg(
        count("*").alias("total_dot_balls")
    ) \
    .orderBy(desc("total_dot_balls"))

dot_balls.show(10)

# Team Performance Analysis
# Analysis 1 – Teamwise total runs scored
team_runs = df.groupBy("batting_team") \
    .agg(
        sum("total_runs").alias("total_runs")
    ) \
    .orderBy(desc("total_runs"))

team_runs.show()

# Analysis 2 – Teamwise wickets lost
team_wickets = df.groupBy("batting_team") \
    .agg(
        sum("is_wicket").alias("total_wickets_lost")
    ) \
    .orderBy(desc("total_wickets_lost"))

team_wickets.show()

# Analysis 3 – Team-wise boundaries
team_boundaries = df.groupBy("batting_team") \
    .agg(
        sum(
            when(col("batsman_runs") == 4, 1)
            .otherwise(0)
        ).alias("total_fours"),

        sum(
            when(col("batsman_runs") == 6, 1)
            .otherwise(0)
        ).alias("total_sixes")
    ) \
    .orderBy(desc("total_sixes"))

team_boundaries.show()

# Match-wise Analysis
# Analysis 1 – Calculate inning-wise total runs scored
innings_stats = df.filter(
    col("inning").isin(1, 2)
).groupBy(
    "match_id",
    "inning",
    "batting_team"
).agg(
    sum("total_runs").alias("total_runs"),

    sum("is_wicket").alias("total_wickets")
)

innings_stats.orderBy(
    desc("total_runs")
).show(10)

# Analysis 2 - Average innings score
average_score = innings_stats.agg(
    round(
        avg("total_runs"),
        2
    ).alias("average_innings_score")
)

average_score.show()

# Analysis 3 - Highest scoring matches
match_scores = innings_stats.groupBy(
    "match_id"
).agg(
    sum("total_runs").alias("match_total_runs")
).orderBy(
    desc("match_total_runs")
)

match_scores.show(10)

# Over-wise Analysis
# Analysis 1 - Runs scored in each over
over_analysis = df.filter(
    col("inning").isin(1, 2)
).groupBy(
    "over"
).agg(
    sum("total_runs").alias("total_runs"),

    sum("is_wicket").alias("total_wickets"),

    round(
        avg("total_runs"),
        2
    ).alias("average_runs_per_delivery")
).orderBy("over")

over_analysis.show(20)

# Powerplay, Middle and Death Overs
# Analysis – Phase-wise performance
phase_df = df.filter(
    col("inning").isin(1, 2)
).withColumn(
    "phase",

    when(
        col("over").between(0, 5),
        "Powerplay"
    ).when(
        col("over").between(6, 14),
        "Middle Overs"
    ).otherwise(
        "Death Overs"
    )
)

phase_analysis = phase_df.groupBy(
    "phase"
).agg(
    sum("total_runs").alias("total_runs"),

    sum("is_wicket").alias("total_wickets"),

    sum(
        when(
            ~col("extras_type").isin("wides", "noballs"),
            1
        ).otherwise(0)
    ).alias("legal_balls")
)

phase_analysis = phase_analysis.withColumn(
    "run_rate",
    round(
        col("total_runs") * 6 /
        col("legal_balls"),
        2
    )
)

phase_analysis.show()

# Extras Analysis
# Analysis – Extras by type
extras_analysis = df.filter(
    col("extra_runs") > 0
).groupBy(
    "extras_type"
).agg(
    sum("extra_runs").alias("total_extra_runs"),

    count("*").alias("total_deliveries")
).orderBy(
    desc("total_extra_runs")
)

extras_analysis.show()

# Analysis – Total extras by team
team_extras = df.groupBy(
    "batting_team"
).agg(
    sum("extra_runs").alias("total_extras")
).orderBy(
    desc("total_extras")
)

team_extras.show(10)

# Dismissal Analysis
# Analysis – Most common dismissal types
dismissal_analysis = df.filter(
    col("is_wicket") == 1
).groupBy(
    "dismissal_kind"
).agg(
    count("*").alias("total_dismissals")
).orderBy(
    desc("total_dismissals")
)

dismissal_analysis.show()

#Analysis – Team-wise dismissal comparison
team_dismissals = df.filter(
    col("is_wicket") == 1
).groupBy(
    "batting_team",
    "dismissal_kind"
).agg(
    count("*").alias("total_dismissals")
).orderBy(
    "batting_team",
    desc("total_dismissals")
)

team_dismissals.show(50)

# All analytical results
analytics = {
    "batsman_runs": batsman_runs,
    "boundary_stats": boundary_stats,
    "batsman_stats": batsman_stats,
    "batting_average": batting_average,
    "bowler_wickets": bowler_wickets,
    "bowler_stats": bowler_stats,
    "dot_balls": dot_balls,
    "team_runs": team_runs,
    "team_wickets": team_wickets,
    "team_boundaries": team_boundaries,
    "innings_stats": innings_stats,
    "match_scores": match_scores,
    "over_analysis": over_analysis,
    "phase_analysis": phase_analysis,
    "extras_analysis": extras_analysis,
    "team_extras": team_extras,
    "dismissal_analysis": dismissal_analysis,
    "team_dismissals": team_dismissals
}

for name, result_df in analytics.items():

    result_df.write \
        .mode("overwrite") \
        .parquet(f"../output/analytics/{name}")

    print(name, "saved successfully")