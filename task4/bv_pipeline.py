"""Упрощённый конвейер стенда: источник -> STG -> DDS -> MART, всё в памяти.

STG  - сырые ответы источника: список страниц, как JSON из API.
DDS  - нормализованные таблицы: поездки (fact_trip), станции, даты.
MART - витрины: спрос по часам и показатели станций.
Здесь же внесение дефектов в STG и DDS.
"""
import copy
import random
import zlib

import polars as pl

from bv_rules import DURATION_MAX, DURATION_MIN

TS_FORMAT = "%Y-%m-%dT%H:%M:%S"
# названия столбцов в файлах HSL -> ключи записей, с которыми работает конвейер
TRIP_FIELDS = {
    "trip_id": "trip_id",
    "Departure": "departure",
    "Return": "return",
    "Departure station id": "departure_station_id",
    "Return station id": "return_station_id",
    "Covered distance (m)": "distance_m",
    "Duration (sec.)": "duration_s",
}
REC_COLS = list(TRIP_FIELDS.values())


# ---------- источник ----------

def read_source(folder):
    """Читает trips.csv и stations.csv. Все поля поездок остаются строками, как в источнике."""
    trips = pl.read_csv(f"{folder}/trips.csv", infer_schema_length=0).rename(TRIP_FIELDS)
    raw = pl.read_csv(f"{folder}/stations.csv", infer_schema_length=0)
    raw = raw.rename({c: c.lstrip("﻿") for c in raw.columns})
    stations = raw.select(
        pl.col("ID").alias("station_id"),
        pl.col("Nimi").alias("name"),
        pl.col("Kaupunki").alias("city"),
        pl.col("Kapasiteet").cast(pl.Int64, strict=False).alias("capacity"),
        pl.col("x").cast(pl.Float64, strict=False).alias("lon"),
        pl.col("y").cast(pl.Float64, strict=False).alias("lat"),
    )
    return trips.select(REC_COLS), stations


def _ts(name):
    """Время из текста. В источнике встречается и запись без времени: только дата."""
    col = pl.col(name)
    return pl.coalesce(col.str.to_datetime(TS_FORMAT, strict=False),
                       col.str.to_datetime("%Y-%m-%d", strict=False))


def _duration():
    return pl.col("duration_s").cast(pl.Float64, strict=False).cast(pl.Int64, strict=False)


def clean_trips(trips, stations):
    """Оставляет поездки, которые проходят все правила. Это очищенный (эталонный) набор."""
    known = stations["station_id"].to_list()
    ok = (
        pl.all_horizontal([pl.col(c).is_not_null() for c in REC_COLS])
        & pl.col("departure_station_id").is_in(known)
        & pl.col("return_station_id").is_in(known)
        & _duration().is_between(DURATION_MIN, DURATION_MAX)
        & (pl.col("distance_m").cast(pl.Float64, strict=False) >= 0)
        & (_ts("return") >= _ts("departure"))
    )
    return trips.filter(ok.fill_null(False))


def scale_trips(trips, n):
    """Набор из n поездок. Если поездок не хватает, набор повторяется с новыми номерами."""
    if n <= trips.height:
        return trips.head(n)
    parts, k = [], 0
    while sum(p.height for p in parts) < n:
        shift = k * 100_000_000
        parts.append(trips.with_columns(
            (pl.col("trip_id").cast(pl.Int64) + shift).cast(pl.String).alias("trip_id")))
        k += 1
    return pl.concat(parts).head(n)


# ---------- STG ----------

def make_stg(trips, page_size=20000):
    """Режет поездки на страницы, как их отдаёт API: {"page": n, "trips": [...]}."""
    pages = []
    for i, start in enumerate(range(0, max(trips.height, 1), page_size)):
        pages.append({"page": i, "trips": trips.slice(start, page_size).to_dicts()})
    return pages


STG_ACTIONS = ["drop_key_trips", "drop_field_trip_id", "drop_field_departure",
               "nonnumeric_trip_id", "duplicate_first", "duration_out_of_range"]


def mutate_trips(payload, actions, count, rng=None):
    """Возвращает испорченную копию страницы поездок. Исходная страница не меняется."""
    rng = rng or random.Random()
    payload = copy.deepcopy(payload)
    arr = payload.get("trips")
    for action in actions:
        if action not in STG_ACTIONS:
            raise ValueError(f"неизвестное действие STG: {action}")
        if action == "drop_key_trips":
            payload.pop("trips", None)
            arr = None
            continue
        if not isinstance(arr, list) or not arr:
            continue
        n = max(1, min(int(count), len(arr)))
        if action == "duplicate_first":
            arr.extend(copy.deepcopy(arr[0]) for _ in range(n))
            continue
        for i in rng.sample(range(len(arr)), k=n):
            rec = arr[i]
            if action == "drop_field_trip_id":
                rec.pop("trip_id", None)
            elif action == "drop_field_departure":
                rec.pop("departure", None)
            elif action == "nonnumeric_trip_id":
                rec["trip_id"] = f"id-{rec.get('trip_id')}"
            elif action == "duration_out_of_range":
                rec["duration_s"] = 999999
    return payload


def mutate_stg(pages, actions, count, seed):
    """Ветка STG: портится первая страница, остальные берутся как есть."""
    rng = random.Random(zlib.crc32(f"{seed}:{','.join(actions)}".encode()))
    return [mutate_trips(pages[0], actions, count, rng)] + pages[1:]


def stg_frames(pages):
    """Таблицы этапа E: страницы и записи поездок. Все поля записей - текст."""
    page_rows, recs = [], []
    for i, page in enumerate(pages):
        trips = page.get("trips")
        is_list = isinstance(trips, list)
        page_rows.append({"page_id": i, "has_trips": int(is_list), "n_records": len(trips) if is_list else 0})
        if is_list:
            for r in trips:
                recs.append({k: (None if r.get(k) is None else str(r.get(k))) for k in REC_COLS})
    pages_df = pl.DataFrame(page_rows, schema={"page_id": pl.Int64, "has_trips": pl.Int64, "n_records": pl.Int64})
    records = pl.DataFrame(recs, schema={k: pl.String for k in REC_COLS})
    return {"pages": pages_df, "records": records}


# ---------- DDS ----------

def build_dds(records, stations):
    """Строит нормализованный слой из записей STG: поездки, станции, даты."""
    fact = records.select(
        pl.col("trip_id").cast(pl.Int64, strict=False),
        _ts("departure").alias("departure_ts"),
        _ts("return").alias("return_ts"),
        pl.col("departure_station_id"),
        pl.col("return_station_id"),
        pl.col("distance_m").cast(pl.Float64, strict=False),
        _duration().alias("duration_s"),
    ).with_columns(pl.col("departure_ts").dt.date().alias("date_key"))
    # повтор номера поездки не загружается второй раз
    fact = fact.unique(subset=["trip_id"], keep="first", maintain_order=True)
    dim_date = (fact.filter(pl.col("date_key").is_not_null()).select("date_key").unique()
                .with_columns(pl.col("date_key").dt.weekday().cast(pl.Int64).alias("dow"))
                .with_columns((pl.col("dow") >= 6).alias("is_weekend")))
    return {"fact_trip": fact, "dim_station": stations, "dim_date": dim_date}


# что портит каждое действие: столбец -> новое значение
_DDS_SET = {
    "null_departure_station": {"departure_station_id": pl.lit(None, dtype=pl.String)},
    "null_return_station": {"return_station_id": pl.lit(None, dtype=pl.String)},
    "unknown_departure_station": {"departure_station_id": pl.lit("X999")},
    "duration_out_of_range": {"duration_s": pl.lit(10_000_000, dtype=pl.Int64)},
    "return_before_departure": {"return_ts": pl.col("departure_ts") - pl.duration(hours=1)},
    "null_departure_ts": {"departure_ts": pl.lit(None, dtype=pl.Datetime("us")),
                          "date_key": pl.lit(None, dtype=pl.Date)},
    "negative_distance": {"distance_m": pl.lit(-1.0)},
}
DDS_ACTIONS = list(_DDS_SET)


def mutate_dds(fact, actions, count, seed):
    """Ветка DDS: каждое действие портит count поездок. Выбор поездок задан зерном и повторяем."""
    for action in actions:
        if action not in _DDS_SET:
            raise ValueError(f"неизвестное действие DDS: {action}")
        n = min(int(count), fact.height)
        ids = fact.select("trip_id").sample(n=n, seed=zlib.crc32(f"{seed}:{action}".encode()))["trip_id"].to_list()
        hit = pl.col("trip_id").is_in(ids)
        fact = fact.with_columns([pl.when(hit).then(value).otherwise(pl.col(col)).alias(col)
                                  for col, value in _DDS_SET[action].items()])
    return fact


def dds_frames(dds):
    """Таблицы этапа T."""
    return {
        "fact_trip": dds["fact_trip"].select("trip_id", "departure_ts", "return_ts", "departure_station_id",
                                             "return_station_id", "distance_m", "duration_s"),
        "dim_station": dds["dim_station"].select("station_id"),
    }


# ---------- MART ----------

def build_mart(fact, dim_date):
    """Таблицы этапа L: почасовой спрос по станциям и показатели станции за период."""
    demand = (fact.group_by(pl.col("departure_station_id").alias("station_id"),
                            pl.col("departure_ts").dt.truncate("1h").alias("hour_ts"))
              .agg(pl.len().cast(pl.Int64).alias("rentals"),
                   pl.col("duration_s").mean().alias("avg_duration_s")))
    joined = fact.join(dim_date.select("date_key", "is_weekend"), on="date_key", how="left")
    kpi = (joined.with_columns(
               (pl.col("departure_station_id") == pl.col("return_station_id")).cast(pl.Int64).alias("_round"),
               pl.col("is_weekend").fill_null(False).cast(pl.Int64).alias("_weekend"))
           .group_by(pl.col("departure_station_id").alias("station_id"))
           .agg(pl.len().cast(pl.Int64).alias("trips_out"),
                pl.col("_round").mean().alias("round_trip_rate"),
                pl.col("_weekend").mean().alias("weekend_rate"),
                pl.col("duration_s").mean().alias("avg_duration_s"),
                pl.col("departure_ts").min().alias("first_trip_ts")))
    return {"demand": demand, "kpi": kpi}
