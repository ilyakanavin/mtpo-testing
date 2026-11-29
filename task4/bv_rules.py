"""Правила качества данных - общие для Pandera, Dataframely и эталона."""

# Границы допустимой длительности аренды, секунды.
# Меньше минуты - ложное срабатывание замка, больше пяти часов - предел тарифа HSL.
DURATION_MIN = 60
DURATION_MAX = 18000

# (идентификатор, этап, набор данных, тип проверки, описание)
RULES = [
    # этап E: сырые данные STG
    ("E1_structure_trips", "E", "pages", "структура", "На каждой странице есть непустой ключ trips"),
    ("E2_complete_trip_id", "E", "records", "полнота", "Номер поездки trip_id заполнен"),
    ("E3_complete_departure", "E", "records", "полнота", "Время начала поездки departure заполнено"),
    ("E4_format_trip_id", "E", "records", "формат", "Номер поездки состоит только из цифр"),
    ("E5_range_duration", "E", "records", "диапазон",
     f"Длительность аренды от {DURATION_MIN} до {DURATION_MAX} с"),
    ("E6_unique_trip_id", "E", "records", "уникальность", "Номера поездок не повторяются"),
    # этап T: нормализованный слой DDS
    ("T1_unique_trip", "T", "fact_trip", "уникальность", "Поездка встречается в fact_trip один раз"),
    ("T2_complete_departure_station", "T", "fact_trip", "полнота", "Станция отправления заполнена"),
    ("T3_complete_return_station", "T", "fact_trip", "полнота", "Станция возврата заполнена"),
    ("T4_complete_departure_ts", "T", "fact_trip", "полнота", "Время начала поездки заполнено"),
    ("T5_ref_departure_station", "T", "fact_trip", "ссылочная целостность",
     "Станция отправления есть в справочнике станций"),
    ("T6_ref_return_station", "T", "fact_trip", "ссылочная целостность",
     "Станция возврата есть в справочнике станций"),
    ("T7_range_duration", "T", "fact_trip", "диапазон",
     f"Длительность аренды от {DURATION_MIN} до {DURATION_MAX} с"),
    ("T8_range_distance", "T", "fact_trip", "диапазон", "Расстояние поездки неотрицательно"),
    ("T9_consistency_ts", "T", "fact_trip", "согласованность", "Время возврата не раньше времени начала"),
    # этап L: витрины MART
    ("L1_range_round_trip_rate", "L", "kpi", "диапазон",
     "Доля поездок с возвратом на ту же станцию лежит в [0; 1]"),
    ("L2_range_weekend_rate", "L", "kpi", "диапазон", "Доля поездок в выходные лежит в [0; 1]"),
    ("L3_range_avg_duration", "L", "demand", "диапазон",
     f"Средняя длительность аренды за час от {DURATION_MIN} до {DURATION_MAX} с"),
    ("L4_complete_station", "L", "demand", "полнота", "В витрине спроса указана станция"),
    ("L5_complete_hour", "L", "demand", "полнота", "В витрине спроса указан час"),
    ("L6_complete_first_trip", "L", "kpi", "полнота", "У станции известно время первой поездки"),
    ("L7_unique_station_hour", "L", "demand", "уникальность",
     "Пара станция-час встречается в витрине спроса один раз"),
]

# какие наборы данных проверяются на каждом этапе
STAGE_FRAMES = {"E": ["pages", "records"], "T": ["fact_trip", "dim_station"], "L": ["demand", "kpi"]}
# наборы, строки которых считаются объёмом проверяемых данных
COUNTED = {"E": ["records"], "T": ["fact_trip"], "L": ["demand", "kpi"]}


def rules_for(stage):
    return [r for r in RULES if r[1] == stage]


def rule_ids(stage):
    return [r[0] for r in RULES if r[1] == stage]
