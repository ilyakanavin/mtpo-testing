"""Правила качества данных, записанные средствами Pandera (вариант для polars)."""
import pandera.polars as pa
import polars as pl

from bv_rules import DURATION_MAX, DURATION_MIN

NAME = "pandera"


def version():
    import pandera
    return pandera.__version__


def _col(rule_id, make_expr):
    """Своя проверка столбца: make_expr получает столбец и возвращает логическое выражение."""
    return pa.Check(lambda data: data.lazyframe.select(make_expr(pl.col(data.key))), name=rule_id)


def _frame(rule_id, expr):
    """Своя проверка всей таблицы (несколько столбцов сразу)."""
    return pa.Check(lambda data: data.lazyframe.select(expr), name=rule_id)


def _in_duration(col):
    return col.cast(pl.Int64, strict=False).is_between(DURATION_MIN, DURATION_MAX).fill_null(True)


def build_schemas(stage, frames):
    """Возвращает {имя набора: схема pandera} для этапа."""
    if stage == "E":
        return {
            "pages": pa.DataFrameSchema({
                "has_trips": pa.Column(pl.Int64, pa.Check.ge(1)),
                "n_records": pa.Column(pl.Int64, pa.Check.ge(1)),
            }, name="pages"),
            "records": pa.DataFrameSchema({
                "trip_id": pa.Column(pl.String, nullable=False, checks=[
                    _col("E4_format_trip_id", lambda c: c.str.contains(r"^[0-9]+$").fill_null(True)),
                    _col("E6_unique_trip_id", lambda c: c.is_null() | c.is_unique()),
                ]),
                "departure": pa.Column(pl.String, nullable=False),
                "duration_s": pa.Column(pl.String, nullable=True,
                                        checks=_col("E5_range_duration", _in_duration)),
            }, name="records"),
        }
    if stage == "T":
        stations = frames["dim_station"]["station_id"].to_list()

        def known(c):
            return c.is_in(stations).fill_null(True)

        return {
            "fact_trip": pa.DataFrameSchema({
                "trip_id": pa.Column(pl.Int64, nullable=False, unique=True),
                "departure_station_id": pa.Column(pl.String, nullable=False,
                                                  checks=_col("T5_ref_departure_station", known)),
                "return_station_id": pa.Column(pl.String, nullable=False,
                                               checks=_col("T6_ref_return_station", known)),
                "departure_ts": pa.Column(pl.Datetime("us"), nullable=False),
                "return_ts": pa.Column(pl.Datetime("us"), nullable=True),
                "duration_s": pa.Column(pl.Int64, nullable=True, checks=pa.Check.in_range(
                    DURATION_MIN, DURATION_MAX)),
                "distance_m": pa.Column(pl.Float64, nullable=True,
                                        checks=pa.Check.ge(0)),
            }, checks=_frame("T9_consistency_ts",
                             (pl.col("return_ts") >= pl.col("departure_ts")).fill_null(True)),
               name="fact_trip"),
        }
    if stage == "L":
        return {
            "kpi": pa.DataFrameSchema({
                "round_trip_rate": pa.Column(pl.Float64, nullable=True, checks=pa.Check.in_range(0, 1)),
                "weekend_rate": pa.Column(pl.Float64, nullable=True, checks=pa.Check.in_range(0, 1)),
                "first_trip_ts": pa.Column(pl.Datetime("us"), nullable=False),
            }, name="kpi"),
            "demand": pa.DataFrameSchema({
                "station_id": pa.Column(pl.String, nullable=False),
                "hour_ts": pa.Column(pl.Datetime("us"), nullable=False),
                "avg_duration_s": pa.Column(pl.Float64, nullable=True, checks=pa.Check.in_range(
                    DURATION_MIN, DURATION_MAX)),
            }, checks=_frame("L7_unique_station_hour",
                             ~pl.struct("station_id", "hour_ts").is_duplicated()),
               name="demand"),
        }
    raise ValueError(stage)


# Встроенные проверки pandera в отчёте называются по-своему (not_nullable, in_range(...)),
# поэтому сопоставляются с общими правилами по набору, столбцу и виду проверки.
BUILTIN = {
    ("pages", "has_trips", "range"): "E1_structure_trips",
    ("pages", "n_records", "range"): "E1_structure_trips",
    ("records", "trip_id", "null"): "E2_complete_trip_id",
    ("records", "departure", "null"): "E3_complete_departure",
    ("fact_trip", "trip_id", "uniq"): "T1_unique_trip",
    ("fact_trip", "departure_station_id", "null"): "T2_complete_departure_station",
    ("fact_trip", "return_station_id", "null"): "T3_complete_return_station",
    ("fact_trip", "departure_ts", "null"): "T4_complete_departure_ts",
    ("fact_trip", "duration_s", "range"): "T7_range_duration",
    ("fact_trip", "distance_m", "range"): "T8_range_distance",
    ("kpi", "round_trip_rate", "range"): "L1_range_round_trip_rate",
    ("kpi", "weekend_rate", "range"): "L2_range_weekend_rate",
    ("demand", "avg_duration_s", "range"): "L3_range_avg_duration",
    ("demand", "station_id", "null"): "L4_complete_station",
    ("demand", "hour_ts", "null"): "L5_complete_hour",
    ("kpi", "first_trip_ts", "null"): "L6_complete_first_trip",
    # встроенная проверка по списку значений: так правило может записать LLM
    ("fact_trip", "departure_station_id", "isin"): "T5_ref_departure_station",
    ("fact_trip", "return_station_id", "isin"): "T6_ref_return_station",
}


def _kind(check):
    check = check.lower()
    if "null" in check:
        return "null"
    if "uniq" in check:
        return "uniq"
    if check.startswith(("in_range", "greater_than", "less_than")):
        return "range"
    if check.startswith("isin"):
        return "isin"
    return None


def _rule_id(frame, column, check, rule_ids):
    check = str(check)
    for rid in rule_ids:
        if rid in check:
            return rid
    return BUILTIN.get((frame, str(column), _kind(check)))


def validate(schemas, frames, rule_ids):
    """Проверяет наборы этапа. Возвращает ({правило: число строк-нарушений}, родной отчёт)."""
    counts, native = {}, []
    for name, schema in schemas.items():
        try:
            schema.validate(frames[name], lazy=True)
        except pa.errors.SchemaErrors as exc:
            cases = exc.failure_cases
            cols, checks = cases["column"].to_list(), cases["check"].to_list()
            grouped = {}
            for col, check in zip(cols, checks):
                grouped[(str(col), str(check))] = grouped.get((str(col), str(check)), 0) + 1
            for (col, check), n in grouped.items():
                rid = _rule_id(name, col, check, rule_ids)
                native.append({"frame": name, "column": col, "check": check, "rows": n, "rule": rid})
                if rid:
                    # E1 описан двумя проверками столбцов одной страницы: берём наибольшее
                    counts[rid] = max(counts.get(rid, 0), n) if rid.startswith("E1") else counts.get(rid, 0) + n
    return counts, native
