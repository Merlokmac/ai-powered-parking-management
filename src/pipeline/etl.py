from __future__ import annotations

import duckdb
import pandas as pd

from src.pipeline.config import DB_PATH, RAW_DIR, ensure_dirs


def _load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    users = pd.read_csv(RAW_DIR / "users.csv", parse_dates=["registered_at"])
    vehicles = pd.read_csv(RAW_DIR / "vehicles.csv")
    events = pd.read_csv(RAW_DIR / "parking_events.csv", parse_dates=["entry_time", "exit_time"])
    return users, vehicles, events


def _build_dimensions(users: pd.DataFrame, vehicles: pd.DataFrame, events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dim_user = users.copy()

    dim_vehicle = vehicles.copy()

    time_keys = pd.to_datetime(events["entry_time"]).dt.floor("h").drop_duplicates().sort_values()
    dim_time = pd.DataFrame({"entry_hour": time_keys})
    dim_time["time_key"] = dim_time["entry_hour"].dt.strftime("%Y%m%d%H").astype(int)
    dim_time["date"] = dim_time["entry_hour"].dt.date.astype(str)
    dim_time["hour"] = dim_time["entry_hour"].dt.hour
    dim_time["day_of_week"] = dim_time["entry_hour"].dt.day_name()
    dim_time["is_weekend"] = dim_time["entry_hour"].dt.weekday >= 5

    return dim_user, dim_vehicle, dim_time


def _build_fact(events: pd.DataFrame, dim_time: pd.DataFrame) -> pd.DataFrame:
    fact = events.copy()
    fact["entry_hour"] = fact["entry_time"].dt.floor("h")
    fact = fact.merge(dim_time[["entry_hour", "time_key"]], on="entry_hour", how="left")
    fact["is_peak_hour"] = fact["entry_time"].dt.hour.isin([7, 8, 9, 17, 18, 19])
    return fact[[
        "event_id",
        "time_key",
        "vehicle_id",
        "user_id",
        "entry_time",
        "exit_time",
        "duration_minutes",
        "gate_in",
        "gate_out",
        "payment_amount",
        "is_peak_hour",
    ]]


def run_etl_to_warehouse() -> None:
    ensure_dirs()
    users, vehicles, events = _load_raw()
    dim_user, dim_vehicle, dim_time = _build_dimensions(users, vehicles, events)
    fact_parking = _build_fact(events, dim_time)

    con = duckdb.connect(str(DB_PATH))

    con.register("dim_user_df", dim_user)
    con.register("dim_vehicle_df", dim_vehicle)
    con.register("dim_time_df", dim_time)
    con.register("fact_parking_df", fact_parking)

    con.execute("create or replace table dim_user as select * from dim_user_df")
    con.execute("create or replace table dim_vehicle as select * from dim_vehicle_df")
    con.execute("create or replace table dim_time as select * from dim_time_df")
    con.execute("create or replace table fact_parking as select * from fact_parking_df")

    con.execute(
        """
        create or replace table mart_daily_kpi as
        select
            cast(entry_time as date) as event_date,
            count(*) as total_parking_events,
            count(distinct user_id) as total_active_users,
            sum(payment_amount) as total_revenue,
            avg(duration_minutes) as avg_duration_minutes
        from fact_parking
        group by 1
        order by 1
        """
    )

    con.execute(
        """
        create or replace table mart_gender_kpi as
        select
            cast(f.entry_time as date) as event_date,
            u.gender,
            count(*) as events,
            count(distinct f.user_id) as users
        from fact_parking f
        join dim_user u on f.user_id = u.user_id
        group by 1, 2
        order by 1, 2
        """
    )

    con.execute(
        """
        create or replace table mart_hourly_occupancy as
        with base as (
            select
                date_trunc('hour', entry_time) as ts_hour,
                count(*) as entries,
                sum(case when is_peak_hour then 1 else 0 end) as peak_entries
            from fact_parking
            group by 1
        )
        select
            ts_hour,
            entries as occupancy_count,
            peak_entries
        from base
        order by ts_hour
        """
    )

    con.close()


if __name__ == "__main__":
    run_etl_to_warehouse()
    print("Warehouse ETL completed.")
