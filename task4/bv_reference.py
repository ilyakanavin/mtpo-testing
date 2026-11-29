"""Эталон: те же правила, посчитанные напрямую выражениями polars, без библиотек валидации.

С эталонным числом строк-нарушений сверяется результат каждого средства.
"""
import polars as pl

from bv_rules import DURATION_MAX, DURATION_MIN

NAME = "reference"


def _n(df, expr):
    """Число строк, в которых выражение истинно."""
    return int(df.select(expr.fill_null(False).sum()).item())


def _bad_range(col, low, high):
    return pl.col(col).is_not_null() & ~pl.col(col).is_between(low, high)


def counts(stage, frames):
    """Возвращает {правило: число строк-нарушений}; правила без нарушений в словарь не попадают."""
    out = {}
    if stage == "E":
        pages, rec = frames["pages"], frames["records"]
        tid, dur = pl.col("trip_id"), pl.col("duration_s")
        out["E1_structure_trips"] = _n(pages, (pl.col("has_trips") == 0) | (pl.col("n_records") == 0))
        out["E2_complete_trip_id"] = _n(rec, tid.is_null())
        out["E3_complete_departure"] = _n(rec, pl.col("departure").is_null())
        out["E4_format_trip_id"] = _n(rec, tid.is_not_null() & ~tid.str.contains(r"^[0-9]+$"))
        out["E5_range_duration"] = _n(rec, dur.str.contains(r"^-?[0-9]+$")
                                      & ~dur.cast(pl.Int64, strict=False).is_between(DURATION_MIN, DURATION_MAX))
        out["E6_unique_trip_id"] = _n(rec, tid.is_not_null() & tid.is_duplicated())
    elif stage == "T":
        fact = frames["fact_trip"]
        known = frames["dim_station"]["station_id"].to_list()
        dep, ret = pl.col("departure_station_id"), pl.col("return_station_id")
        out["T1_unique_trip"] = _n(fact, pl.col("trip_id").is_duplicated())
        out["T2_complete_departure_station"] = _n(fact, dep.is_null())
        out["T3_complete_return_station"] = _n(fact, ret.is_null())
        out["T4_complete_departure_ts"] = _n(fact, pl.col("departure_ts").is_null())
        out["T5_ref_departure_station"] = _n(fact, dep.is_not_null() & ~dep.is_in(known))
        out["T6_ref_return_station"] = _n(fact, ret.is_not_null() & ~ret.is_in(known))
        out["T7_range_duration"] = _n(fact, _bad_range("duration_s", DURATION_MIN, DURATION_MAX))
        out["T8_range_distance"] = _n(fact, pl.col("distance_m") < 0)
        out["T9_consistency_ts"] = _n(fact, pl.col("return_ts") < pl.col("departure_ts"))
    elif stage == "L":
        demand, kpi = frames["demand"], frames["kpi"]
        out["L1_range_round_trip_rate"] = _n(kpi, _bad_range("round_trip_rate", 0, 1))
        out["L2_range_weekend_rate"] = _n(kpi, _bad_range("weekend_rate", 0, 1))
        out["L3_range_avg_duration"] = _n(demand, _bad_range("avg_duration_s", DURATION_MIN, DURATION_MAX))
        out["L4_complete_station"] = _n(demand, pl.col("station_id").is_null())
        out["L5_complete_hour"] = _n(demand, pl.col("hour_ts").is_null())
        out["L6_complete_first_trip"] = _n(kpi, pl.col("first_trip_ts").is_null())
        out["L7_unique_station_hour"] = _n(demand, pl.struct("station_id", "hour_ts").is_duplicated())
    else:
        raise ValueError(stage)
    return {k: v for k, v in out.items() if v}
