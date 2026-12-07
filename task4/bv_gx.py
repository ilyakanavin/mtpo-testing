# правила в Great Expectations (GX Core) - средство из исходного стенда
# GX проверяет таблицы pandas, поэтому таблицу polars перед проверкой переводим в pandas;
# время перевода входит во время проверки и дополнительно пишется отдельно (convert_ms)
import os
import time

# до импорта: без отправки статистики и без полос прогресса в выводе
os.environ.setdefault("GX_ANALYTICS_ENABLED", "false")
os.environ.setdefault("TQDM_DISABLE", "1")

import logging

import great_expectations as gx
import great_expectations.expectations as gxe

from bv_rules import DURATION_MAX, DURATION_MIN

NAME = "gx"
logging.getLogger("great_expectations").setLevel(logging.WARNING)
# сюда validate кладёт дополнительные замеры последнего запуска
EXTRA = {}
_STATE = {"assets": 0}

# E5: длительность на слое STG - текст. Строка проходит, если это не целое число
# (такие значения правило не оценивает) или целое от 60 до 18000
assert (DURATION_MIN, DURATION_MAX) == (60, 18000), "регулярное выражение E5 написано под эти границы"
_E5_REGEX = r"^(?:(?!-?[0-9]+$).*|6[0-9]|[7-9][0-9]|[1-9][0-9]{2,3}|1[0-7][0-9]{3}|18000)$"


def version():
    return gx.__version__


def _source():
    # контекст и источник данных создаём один раз на процесс
    if "source" not in _STATE:
        context = gx.get_context(mode="ephemeral")
        try:
            # полосы прогресса только мешают: тратят время и засоряют вывод
            from great_expectations.data_context.types.base import ProgressBarsConfig
            context.variables.progress_bars = ProgressBarsConfig(globally=False, metric_calculations=False)
        except Exception:
            pass
        _STATE["source"] = context.data_sources.add_pandas("memory")
    return _STATE["source"]


def _m(rule_id):
    # идентификатор правила кладём в meta ожидания - по нему потом собираем ответ
    return {"rule": rule_id}


def build_schemas(stage, frames):
    # для каждой таблицы - набор ожиданий (expectation suite); здесь же готовим контекст
    _source()
    return {name: _suite(name, items) for name, items in _expectations(stage, frames).items()}


def _expectations(stage, frames):
    if stage == "E":
        return {
            "pages": [
                gxe.ExpectColumnValuesToBeBetween(column="has_trips", min_value=1, meta=_m("E1_structure_trips")),
                gxe.ExpectColumnValuesToBeBetween(column="n_records", min_value=1, meta=_m("E1_structure_trips")),
            ],
            "records": [
                gxe.ExpectColumnValuesToNotBeNull(column="trip_id", meta=_m("E2_complete_trip_id")),
                gxe.ExpectColumnValuesToNotBeNull(column="departure", meta=_m("E3_complete_departure")),
                gxe.ExpectColumnValuesToMatchRegex(column="trip_id", regex=r"^[0-9]+$",
                                                   meta=_m("E4_format_trip_id")),
                gxe.ExpectColumnValuesToMatchRegex(column="duration_s", regex=_E5_REGEX,
                                                   meta=_m("E5_range_duration")),
                gxe.ExpectColumnValuesToBeUnique(column="trip_id", meta=_m("E6_unique_trip_id")),
            ],
        }
    if stage == "T":
        stations = frames["dim_station"]["station_id"].to_list()
        return {"fact_trip": [
            gxe.ExpectColumnValuesToBeUnique(column="trip_id", meta=_m("T1_unique_trip")),
            gxe.ExpectColumnValuesToNotBeNull(column="departure_station_id",
                                              meta=_m("T2_complete_departure_station")),
            gxe.ExpectColumnValuesToNotBeNull(column="return_station_id", meta=_m("T3_complete_return_station")),
            gxe.ExpectColumnValuesToNotBeNull(column="departure_ts", meta=_m("T4_complete_departure_ts")),
            gxe.ExpectColumnValuesToBeInSet(column="departure_station_id", value_set=stations,
                                            meta=_m("T5_ref_departure_station")),
            gxe.ExpectColumnValuesToBeInSet(column="return_station_id", value_set=stations,
                                            meta=_m("T6_ref_return_station")),
            gxe.ExpectColumnValuesToBeBetween(column="duration_s", min_value=DURATION_MIN, max_value=DURATION_MAX,
                                              meta=_m("T7_range_duration")),
            gxe.ExpectColumnValuesToBeBetween(column="distance_m", min_value=0, meta=_m("T8_range_distance")),
            gxe.ExpectColumnPairValuesAToBeGreaterThanB(column_A="return_ts", column_B="departure_ts", or_equal=True,
                                                        ignore_row_if="either_value_is_missing",
                                                        meta=_m("T9_consistency_ts")),
        ]}
    if stage == "L":
        return {
            "kpi": [
                gxe.ExpectColumnValuesToBeBetween(column="round_trip_rate", min_value=0, max_value=1,
                                                  meta=_m("L1_range_round_trip_rate")),
                gxe.ExpectColumnValuesToBeBetween(column="weekend_rate", min_value=0, max_value=1,
                                                  meta=_m("L2_range_weekend_rate")),
                gxe.ExpectColumnValuesToNotBeNull(column="first_trip_ts", meta=_m("L6_complete_first_trip")),
            ],
            "demand": [
                gxe.ExpectColumnValuesToBeBetween(column="avg_duration_s", min_value=DURATION_MIN,
                                                  max_value=DURATION_MAX, meta=_m("L3_range_avg_duration")),
                gxe.ExpectColumnValuesToNotBeNull(column="station_id", meta=_m("L4_complete_station")),
                gxe.ExpectColumnValuesToNotBeNull(column="hour_ts", meta=_m("L5_complete_hour")),
                gxe.ExpectCompoundColumnsToBeUnique(column_list=["station_id", "hour_ts"],
                                                    meta=_m("L7_unique_station_hour")),
            ],
        }
    raise ValueError(stage)


def _suite(name, expectations):
    suite = gx.ExpectationSuite(name=name)
    for expectation in expectations:
        suite.add_expectation(expectation)
    return suite


def _failed(info):
    # ожидание не посчиталось, а упало с исключением (признак лежит в самом словаре или уровнем ниже)
    if not isinstance(info, dict):
        return None
    if info.get("raised_exception"):
        return str(info.get("exception_message"))
    for value in info.values():
        if isinstance(value, dict) and value.get("raised_exception"):
            return str(value.get("exception_message"))
    return None


def run_suite(name, suite, table):
    # одна таблица pandas против одного набора ожиданий; возвращает список (ожидание, число плохих строк)
    _STATE["assets"] += 1
    asset = f"{name}_{_STATE['assets']}"
    batch = (_source().add_dataframe_asset(name=asset)
             .add_batch_definition_whole_dataframe(asset)
             .get_batch(batch_parameters={"dataframe": table}))
    report = batch.validate(suite, result_format="BASIC")
    out = []
    for item in report.results:
        config = item.expectation_config
        error = _failed(item.exception_info)
        if error:
            raise RuntimeError(f"ожидание {config.type} не выполнилось: {error[:300]}")
        out.append((config, int((item.result or {}).get("unexpected_count") or 0)))
    return out


def validate(schemas, frames, rule_ids):
    # возвращает число плохих строк по правилам и сырой отчёт библиотеки
    counts, native = {}, []
    EXTRA.clear()
    convert = 0.0
    for name, suite in schemas.items():
        t = time.perf_counter()
        table = frames[name].to_pandas()
        convert += time.perf_counter() - t
        for config, n in run_suite(name, suite, table):
            if not n:
                continue
            rid = (config.meta or {}).get("rule")
            rid = rid if rid in rule_ids else None
            native.append({"frame": name, "column": str((config.kwargs or {}).get("column", "")),
                           "check": str(config.type), "rows": n, "rule": rid})
            if rid:
                # E1 - это две проверки одной страницы, берём большее
                counts[rid] = max(counts.get(rid, 0), n) if rid.startswith("E1") else counts.get(rid, 0) + n
    EXTRA["convert_ms"] = convert * 1000
    return counts, native
