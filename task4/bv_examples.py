# два примера с известным ответом:
# demo - свой, 8 поездок, 3 станции, 6 дефектов (поездки 3-8)
# reference - таблица домов из руководства Dataframely, ответ опубликован там же:
# https://dataframely.readthedocs.io/stable/guides/quickstart.html
from datetime import datetime

import polars as pl

import bv_dataframely
import bv_gx
import bv_pandera
from bv_rules import rule_ids

STATIONS = ["001", "002", "003"]
# (номер, начало, возврат, станция отправления, станция возврата, расстояние, длительность)
TRIPS = [
    (1, "2025-06-02T08:00:00", "2025-06-02T08:12:00", "001", "002", 1500.0, 720),
    (2, "2025-06-02T08:05:00", "2025-06-02T08:25:00", "002", "003", 2300.0, 1200),
    (3, "2025-06-02T08:10:00", "2025-06-02T08:20:00", None, "001", 1100.0, 600),     # нет станции отправления
    (4, "2025-06-02T09:00:00", "2025-06-02T09:15:00", "003", "999", 1900.0, 900),    # станции 999 нет
    (5, "2025-06-02T09:30:00", "2025-06-02T09:30:30", "001", "001", 0.0, 30),        # короче минуты
    (6, "2025-06-02T10:00:00", "2025-06-02T09:40:00", "002", "001", 1400.0, 1200),   # возврат раньше начала
    (7, "2025-06-02T10:10:00", "2025-06-02T10:30:00", "003", "002", -5.0, 1200),     # отрицательное расстояние
    (8, None, "2025-06-02T11:00:00", "001", "003", 800.0, 480),                      # нет времени начала
]
DEMO_EXPECTED = {
    "T2_complete_departure_station": 1,
    "T4_complete_departure_ts": 1,
    "T6_ref_return_station": 1,
    "T7_range_duration": 1,
    "T8_range_distance": 1,
    "T9_consistency_ts": 1,
}

HOUSES = [("01234", 2, 1, 100000.0), ("01234", 2, 2, 110000.0), ("1", 1, 1, 50000.0),
          ("213", None, 1, 80000.0), ("123", None, 0, 60000.0), ("213", 2, 8, 160000.0)]
HOUSES_EXPECTED = {
    "reasonable_bathroom_to_bedroom_ratio": 1,
    "minimum_zip_code_count": 2,
    "zip_code|min_length": 1,
    "num_bedrooms|nullability": 2,
}


def demo_frames():
    def ts(value):
        return datetime.fromisoformat(value) if value else None

    cols = list(zip(*TRIPS))
    fact = pl.DataFrame({
        "trip_id": pl.Series("trip_id", list(cols[0]), dtype=pl.Int64),
        "departure_ts": pl.Series("departure_ts", list([ts(v) for v in cols[1]]), dtype=pl.Datetime("us")),
        "return_ts": pl.Series("return_ts", list([ts(v) for v in cols[2]]), dtype=pl.Datetime("us")),
        "departure_station_id": pl.Series("departure_station_id", list(cols[3]), dtype=pl.String),
        "return_station_id": pl.Series("return_station_id", list(cols[4]), dtype=pl.String),
        "distance_m": pl.Series("distance_m", list(cols[5]), dtype=pl.Float64),
        "duration_s": pl.Series("duration_s", list(cols[6]), dtype=pl.Int64),
    })
    return {"fact_trip": fact, "dim_station": pl.DataFrame({"station_id": STATIONS})}


def run_demo(log=print):
    frames, ids, ok = demo_frames(), rule_ids("T"), True
    for runner in (bv_pandera, bv_dataframely, bv_gx):
        counts, _native = runner.validate(runner.build_schemas("T", frames), frames, ids)
        same = counts == DEMO_EXPECTED
        ok &= same
        log(f"{runner.NAME} {runner.version()}: {dict(sorted(counts.items()))} -> "
            f"{'совпало с эталоном' if same else 'НЕ СОВПАЛО с эталоном'}")
    return ok


def _house_dataframely(df):
    import dataframely as dy

    class HouseSchema(dy.Schema):
        zip_code = dy.String(nullable=False, min_length=3)
        num_bedrooms = dy.UInt8(nullable=False)
        num_bathrooms = dy.UInt8(nullable=False)
        price = dy.Float64(nullable=False)

        @dy.rule()
        def reasonable_bathroom_to_bedroom_ratio(cls) -> pl.Expr:
            ratio = pl.col("num_bathrooms") / pl.col("num_bedrooms")
            return (ratio >= 1 / 3) & (ratio <= 3)

        @dy.rule()
        def minimum_zip_code_count(cls) -> pl.Expr:
            return (pl.len() >= 2).over("zip_code")

    _good, failure = HouseSchema.filter(df, cast=True)
    return {k: int(v) for k, v in failure.counts().items()}


def _house_pandera(df):
    import pandera.polars as pa

    ratio = pl.col("num_bathrooms") / pl.col("num_bedrooms")
    schema = pa.DataFrameSchema({
        "zip_code": pa.Column(pl.String, nullable=False, checks=pa.Check(
            lambda d: d.lazyframe.select(pl.col(d.key).str.len_bytes() >= 3), name="zip_code|min_length")),
        "num_bedrooms": pa.Column(pl.UInt8, nullable=False),
        "num_bathrooms": pa.Column(pl.UInt8, nullable=False),
        "price": pa.Column(pl.Float64, nullable=False),
    }, checks=[
        pa.Check(lambda d: d.lazyframe.select(((ratio >= 1 / 3) & (ratio <= 3)).fill_null(True)),
                 name="reasonable_bathroom_to_bedroom_ratio"),
        pa.Check(lambda d: d.lazyframe.select((pl.len() >= 2).over("zip_code")),
                 name="minimum_zip_code_count"),
    ], coerce=True)
    counts = {}
    try:
        schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        cases = exc.failure_cases
        for col, check in zip(cases["column"].to_list(), cases["check"].to_list()):
            name = str(check)
            if "null" in name.lower():
                name = f"{col}|nullability"
            counts[name] = counts.get(name, 0) + 1
    return counts


def _house_gx(df):
    import great_expectations.expectations as gxe

    # в Great Expectations нет ожидания с произвольным выражением по строке,
    # поэтому отношение и число домов с тем же индексом считаем заранее отдельными столбцами
    table = df.with_columns(
        (pl.col("num_bathrooms") / pl.col("num_bedrooms")).alias("ratio"),
        pl.len().over("zip_code").alias("zip_count"),
    ).to_pandas()
    names = {
        "expect_column_values_to_be_between|ratio": "reasonable_bathroom_to_bedroom_ratio",
        "expect_column_values_to_be_between|zip_count": "minimum_zip_code_count",
        "expect_column_value_lengths_to_be_between|zip_code": "zip_code|min_length",
        "expect_column_values_to_not_be_null|num_bedrooms": "num_bedrooms|nullability",
    }
    suite = bv_gx._suite("houses", [
        gxe.ExpectColumnValuesToBeBetween(column="ratio", min_value=1 / 3, max_value=3),
        gxe.ExpectColumnValuesToBeBetween(column="zip_count", min_value=2),
        gxe.ExpectColumnValueLengthsToBeBetween(column="zip_code", min_value=3),
        gxe.ExpectColumnValuesToNotBeNull(column="num_bedrooms"),
    ])
    counts = {}
    for config, n in bv_gx.run_suite("houses", suite, table):
        if n:
            counts[names[f"{config.type}|{config.kwargs.get('column')}"]] = n
    return counts


def run_reference(log=print):
    cols = list(zip(*HOUSES))
    df = pl.DataFrame({
        "zip_code": pl.Series("zip_code", list(cols[0]), dtype=pl.String),
        "num_bedrooms": pl.Series("num_bedrooms", list(cols[1]), dtype=pl.Int64),
        "num_bathrooms": pl.Series("num_bathrooms", list(cols[2]), dtype=pl.Int64),
        "price": pl.Series("price", list(cols[3]), dtype=pl.Float64),
    })
    ok = True
    for name, fn in (("dataframely", _house_dataframely), ("pandera", _house_pandera), ("gx", _house_gx)):
        counts = fn(df)
        same = counts == HOUSES_EXPECTED
        ok &= same
        log(f"{name}: {dict(sorted(counts.items()))} -> {'совпало с эталоном' if same else 'НЕ СОВПАЛО с эталоном'}")
    return ok
