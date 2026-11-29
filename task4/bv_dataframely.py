"""Те же правила качества данных, записанные средствами Dataframely."""
import dataframely as dy
import polars as pl

from bv_rules import DURATION_MAX, DURATION_MIN

NAME = "dataframely"


def version():
    return dy.__version__


def build_schemas(stage, frames):
    """Возвращает {имя набора: класс-схема dataframely} для этапа."""
    if stage == "E":
        class Pages(dy.Schema):
            has_trips = dy.Int64(nullable=False, min=1)
            n_records = dy.Int64(nullable=False, min=1)

        class Records(dy.Schema):
            trip_id = dy.String(nullable=False, regex=r"^[0-9]+$")
            departure = dy.String(nullable=False)
            duration_s = dy.String(nullable=True)

            @dy.rule()
            def E5_range_duration(cls) -> pl.Expr:
                return (pl.col("duration_s").cast(pl.Int64, strict=False)
                        .is_between(DURATION_MIN, DURATION_MAX).fill_null(True))

            @dy.rule()
            def E6_unique_trip_id(cls) -> pl.Expr:
                return pl.col("trip_id").is_null() | pl.col("trip_id").is_unique()

        return {"pages": Pages, "records": Records}
    if stage == "T":
        stations = frames["dim_station"]["station_id"].to_list()

        class FactTrip(dy.Schema):
            trip_id = dy.Int64(primary_key=True)
            departure_station_id = dy.String(nullable=False)
            return_station_id = dy.String(nullable=False)
            departure_ts = dy.Datetime(nullable=False)
            return_ts = dy.Datetime(nullable=True)
            duration_s = dy.Int64(nullable=True, min=DURATION_MIN, max=DURATION_MAX)
            distance_m = dy.Float64(nullable=True, min=0)

            @dy.rule()
            def T5_ref_departure_station(cls) -> pl.Expr:
                return pl.col("departure_station_id").is_in(stations).fill_null(True)

            @dy.rule()
            def T6_ref_return_station(cls) -> pl.Expr:
                return pl.col("return_station_id").is_in(stations).fill_null(True)

            @dy.rule()
            def T9_consistency_ts(cls) -> pl.Expr:
                return (pl.col("return_ts") >= pl.col("departure_ts")).fill_null(True)

        return {"fact_trip": FactTrip}
    if stage == "L":
        class Kpi(dy.Schema):
            round_trip_rate = dy.Float64(nullable=True, min=0, max=1)
            weekend_rate = dy.Float64(nullable=True, min=0, max=1)
            first_trip_ts = dy.Datetime(nullable=False)

        class Demand(dy.Schema):
            station_id = dy.String(nullable=False)
            hour_ts = dy.Datetime(nullable=False)
            avg_duration_s = dy.Float64(nullable=True, min=DURATION_MIN, max=DURATION_MAX)

            @dy.rule()
            def L7_unique_station_hour(cls) -> pl.Expr:
                return ~pl.struct("station_id", "hour_ts").is_duplicated()

        return {"kpi": Kpi, "demand": Demand}
    raise ValueError(stage)


# Имена встроенных правил dataframely -> идентификатор общего правила
BUILTIN = {
    ("pages", "has_trips|min"): "E1_structure_trips",
    ("pages", "n_records|min"): "E1_structure_trips",
    ("records", "trip_id|nullability"): "E2_complete_trip_id",
    ("records", "departure|nullability"): "E3_complete_departure",
    ("records", "trip_id|regex"): "E4_format_trip_id",
    ("fact_trip", "primary_key"): "T1_unique_trip",
    ("fact_trip", "departure_station_id|nullability"): "T2_complete_departure_station",
    ("fact_trip", "return_station_id|nullability"): "T3_complete_return_station",
    ("fact_trip", "departure_ts|nullability"): "T4_complete_departure_ts",
    ("fact_trip", "duration_s|min"): "T7_range_duration",
    ("fact_trip", "duration_s|max"): "T7_range_duration",
    ("fact_trip", "distance_m|min"): "T8_range_distance",
    ("kpi", "round_trip_rate|min"): "L1_range_round_trip_rate",
    ("kpi", "round_trip_rate|max"): "L1_range_round_trip_rate",
    ("kpi", "weekend_rate|min"): "L2_range_weekend_rate",
    ("kpi", "weekend_rate|max"): "L2_range_weekend_rate",
    ("demand", "avg_duration_s|min"): "L3_range_avg_duration",
    ("demand", "avg_duration_s|max"): "L3_range_avg_duration",
    ("demand", "station_id|nullability"): "L4_complete_station",
    ("demand", "hour_ts|nullability"): "L5_complete_hour",
    ("kpi", "first_trip_ts|nullability"): "L6_complete_first_trip",
}


def validate(schemas, frames, rule_ids):
    """Проверяет наборы этапа. Возвращает ({правило: число строк-нарушений}, родной отчёт)."""
    counts, native = {}, []
    for name, schema in schemas.items():
        df = frames[name].select(schema.column_names())
        _good, failure = schema.filter(df, cast=True)
        for rule, n in failure.counts().items():
            rid = rule if rule in rule_ids else BUILTIN.get((name, rule))
            native.append({"frame": name, "check": rule, "rows": int(n), "rule": rid})
            if rid:
                counts[rid] = max(counts.get(rid, 0), int(n)) if rid.startswith("E1") else counts.get(rid, 0) + int(n)
    return counts, native
