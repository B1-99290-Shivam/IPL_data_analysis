
import streamlit as st
import plotly.express as px

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sum as spark_sum


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="IPL Data Analysis",
    page_icon="🏏",
    layout="wide"
)

st.title("🏏 IPL DATA ANALYSIS DASHBOARD")



# ==========================================
# 2. CREATE SPARK SESSION
# ==========================================

@st.cache_resource
def create_spark():

    return SparkSession.builder \
        .appName("IPL_Streamlit_Dashboard") \
        .master("local[*]") \
        .getOrCreate()


spark = create_spark()


# ==========================================
# 3. LOAD PHASE 2 DATA
# ==========================================

BASE_PATH = "output/analytics/"


@st.cache_data
def load_data(folder):

    path = BASE_PATH + folder

    df = spark.read.parquet(path)

    return [row.asDict() for row in df.collect()]


# Batsman data
batsman_runs = load_data("batsman_runs")
boundary_stats = load_data("boundary_stats")
batsman_stats = load_data("batsman_stats")
batting_average = load_data("batting_average")

# Bowler data
bowler_wickets = load_data("bowler_wickets")
bowler_stats = load_data("bowler_stats")
dot_balls = load_data("dot_balls")

# Team data
team_runs = load_data("team_runs")
team_wickets = load_data("team_wickets")
team_boundaries = load_data("team_boundaries")

# Match data
innings_stats = load_data("innings_stats")
match_scores = load_data("match_scores")
over_analysis = load_data("over_analysis")
phase_analysis = load_data("phase_analysis")

# Extras and dismissal data
extras_analysis = load_data("extras_analysis")
team_extras = load_data("team_extras")
dismissal_analysis = load_data("dismissal_analysis")
team_dismissals = load_data("team_dismissals")


# ==========================================
# 4. HELPER FUNCTIONS
# ==========================================

def chart(data, x, y, title, chart_type="bar"):

    if not data:
        st.warning("No data available for this chart.")
        return

    if chart_type == "line":
        fig = px.line(
            data,
            x=x,
            y=y,
            markers=True,
            title=title
        )
    else:
        fig = px.bar(
            data,
            x=x,
            y=y,
            title=title,
            text=y
        )

    fig.update_layout(
        template="plotly_white",
        xaxis_title=x.replace("_", " ").title(),
        yaxis_title=y.replace("_", " ").title()
    )

    st.plotly_chart(fig, use_container_width=True)


def show_table(data):

    if data:
        st.dataframe(data, use_container_width=True)
    else:
        st.info("No records available.")


def top_records(data, column, limit=10, ascending=False):

    return sorted(
        data,
        key=lambda row: row[column] if row[column] is not None else 0,
        reverse=not ascending
    )[:limit]


# ==========================================
# 5. SIDEBAR NAVIGATION
# ==========================================

section = st.sidebar.radio(
    "Dashboard Navigation",
    [
        "IPL Overview",
        "Batsman Analysis",
        "Bowler Analysis",
        "Team Analysis",
        "Match Analysis",
        "Extras & Dismissals"
    ]
)


# ==========================================
# 6. IPL OVERVIEW
# ==========================================

if section == "IPL Overview":

    st.header("IPL Overview")

    total_runs = sum(
        row["total_runs"] or 0 for row in team_runs
    )

    total_teams = len(team_runs)
    total_batsmen = len(batsman_runs)
    total_bowlers = len(bowler_wickets)

    total_matches = len({
        row["match_id"] for row in innings_stats
    })

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Matches", f"{total_matches:,}")
    c2.metric("Teams", total_teams)
    c3.metric("Batsmen", total_batsmen)
    c4.metric("Bowlers", total_bowlers)
    c5.metric("Total Runs", f"{total_runs:,}")

    st.divider()

    st.subheader("Top 10 Batsmen")

    chart(
        top_records(batsman_runs, "total_runs"),
        "batter",
        "total_runs",
        "Top 10 Batsmen by Runs"
    )

    st.subheader("Team-wise Runs")

    chart(
        team_runs,
        "batting_team",
        "total_runs",
        "Team-wise Total Runs"
    )


# ==========================================
# 7. BATSMAN ANALYSIS
# ==========================================

elif section == "Batsman Analysis":

    st.header("Batsman Performance Analysis")

    batter_names = sorted(
        row["batter"] for row in batsman_runs
        if row["batter"] is not None
    )

    selected_batter = st.selectbox(
        "Select Batsman",
        batter_names
    )

    runs_row = next(
        (r for r in batsman_runs
         if r["batter"] == selected_batter),
        None
    )

    stats_row = next(
        (r for r in batsman_stats
         if r["batter"] == selected_batter),
        None
    )

    avg_row = next(
        (r for r in batting_average
         if r["batter"] == selected_batter),
        None
    )

    boundary_row = next(
        (r for r in boundary_stats
         if r["batter"] == selected_batter),
        None
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Runs",
        runs_row["total_runs"] if runs_row else 0
    )

    c2.metric(
        "Strike Rate",
        stats_row["strike_rate"] if stats_row else "N/A"
    )

    c3.metric(
        "Batting Average",
        avg_row["batting_average"] if avg_row else "N/A"
    )

    c4.metric(
        "Fours",
        boundary_row["total_fours"] if boundary_row else 0
    )

    st.metric(
        "Sixes",
        boundary_row["total_sixes"] if boundary_row else 0
    )

    st.divider()

    st.subheader("Top 10 Batsmen by Strike Rate")

    eligible_batsmen = [
        row for row in batsman_stats
        if row["balls_faced"] >= 100
    ]

    chart(
        top_records(
            eligible_batsmen,
            "strike_rate"
        ),
        "batter",
        "strike_rate",
        "Batsman Strike Rate"
    )

    st.subheader("Top 10 Batsmen by Batting Average")

    chart(
        top_records(
            batting_average,
            "batting_average"
        ),
        "batter",
        "batting_average",
        "Batting Average"
    )


# ==========================================
# 8. BOWLER ANALYSIS
# ==========================================

elif section == "Bowler Analysis":

    st.header("Bowler Performance Analysis")

    bowler_names = sorted(
        row["bowler"] for row in bowler_wickets
        if row["bowler"] is not None
    )

    selected_bowler = st.selectbox(
        "Select Bowler",
        bowler_names
    )

    wicket_row = next(
        (r for r in bowler_wickets
         if r["bowler"] == selected_bowler),
        None
    )

    economy_row = next(
        (r for r in bowler_stats
         if r["bowler"] == selected_bowler),
        None
    )

    dot_row = next(
        (r for r in dot_balls
         if r["bowler"] == selected_bowler),
        None
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Wickets",
        wicket_row["total_wickets"] if wicket_row else 0
    )

    c2.metric(
        "Economy",
        economy_row["economy"] if economy_row else "N/A"
    )

    c3.metric(
        "Dot Balls",
        dot_row["total_dot_balls"] if dot_row else 0
    )

    st.divider()

    st.subheader("Top 10 Wicket Takers")

    chart(
        top_records(bowler_wickets, "total_wickets"),
        "bowler",
        "total_wickets",
        "Top 10 Bowlers by Wickets"
    )

    st.subheader("Most Economical Bowlers")

    eligible_economy = [
        row for row in bowler_stats
        if row["legal_balls"] >= 120
        and row["economy"] is not None
    ]

    chart(
        top_records(
            eligible_economy,
            "economy",
            ascending=True
        ),
        "bowler",
        "economy",
        "Best Economy Rates"
    )


# ==========================================
# 9. TEAM ANALYSIS
# ==========================================

elif section == "Team Analysis":

    st.header("Team Performance Analysis")

    chart(
        team_runs,
        "batting_team",
        "total_runs",
        "Team-wise Total Runs"
    )

    chart(
        team_wickets,
        "batting_team",
        "total_wickets_lost",
        "Team-wise Wickets Lost"
    )

    st.subheader("Team-wise Boundaries")

    boundary_type = st.radio(
        "Select Boundary Type",
        ["Fours", "Sixes"],
        horizontal=True
    )

    if boundary_type == "Fours":
        y_column = "total_fours"
    else:
        y_column = "total_sixes"

    chart(
        team_boundaries,
        "batting_team",
        y_column,
        f"Team-wise {boundary_type}"
    )

    st.subheader("Team-wise Extras")

    chart(
        team_extras,
        "batting_team",
        "total_extras",
        "Extras by Team"
    )


# ==========================================
# 10. MATCH ANALYSIS
# ==========================================

elif section == "Match Analysis":

    st.header("Match and Over Analysis")

    st.subheader("Highest Scoring Matches")

    chart(
        top_records(
            match_scores,
            "match_total_runs"
        ),
        "match_id",
        "match_total_runs",
        "Highest Match Totals"
    )

    st.subheader("Innings-wise Scores")

    show_table(
        top_records(
            innings_stats,
            "total_runs"
        )
    )

    st.subheader("Over-wise Run Analysis")

    chart(
        sorted(over_analysis, key=lambda r: r["over"]),
        "over",
        "total_runs",
        "Runs Scored in Each Over",
        "line"
    )

    st.subheader("Over-wise Wickets")

    chart(
        sorted(over_analysis, key=lambda r: r["over"]),
        "over",
        "total_wickets",
        "Wickets in Each Over",
        "line"
    )

    st.subheader("Phase-wise Run Rate")

    chart(
        phase_analysis,
        "phase",
        "run_rate",
        "Powerplay vs Middle vs Death"
    )

    show_table(phase_analysis)


# ==========================================
# 11. EXTRAS AND DISMISSALS
# ==========================================

elif section == "Extras & Dismissals":

    st.header("Extras Analysis")

    chart(
        extras_analysis,
        "extras_type",
        "total_extra_runs",
        "Extras by Type"
    )

    st.subheader("Extras Details")
    show_table(extras_analysis)

    st.divider()

    st.header("Dismissal Analysis")

    chart(
        dismissal_analysis,
        "dismissal_kind",
        "total_dismissals",
        "Dismissals by Type"
    )

    st.subheader("Team-wise Dismissals")

    show_table(team_dismissals)


# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.caption(
    "IPL Data Analysis | "
    "Sunbeam BDA Project | "
    "PySpark + Hive + Streamlit"
)
