"""Блок с LLM: модель пишет схему проверки по описанию правил, схема сверяется с эталоном.

Вопрос блока: одинаково ли хорошо LLM пишет схемы для Pandera и для Dataframely.
Схема, которую вернула модель, выполняется на базовом наборе и на 21 ветке с дефектами (этап T).
Ответ сравнивается с эталонным числом строк-нарушений по каждому из 9 правил.
"""
import os
import re
import time

import polars as pl

import bv_dataframely
import bv_pandera
import bv_reference
from bv_rules import DURATION_MAX, DURATION_MIN, rule_ids, rules_for

COLUMNS = """- trip_id: Int64, номер поездки
- departure_ts: Datetime (микросекунды), время начала
- return_ts: Datetime (микросекунды), время возврата
- departure_station_id: String, станция отправления
- return_station_id: String, станция возврата
- distance_m: Float64, расстояние в метрах
- duration_s: Int64, длительность в секундах"""

_COMMON = """Ты пишешь код на Python. Нужна схема проверки качества данных для таблицы polars
средствами библиотеки {lib}.

Таблица fact_trip, столбцы и типы:
{columns}

Правила (идентификатор - что должно выполняться):
{rules}

Требования к коду:
1. Определи функцию build_schema(stations), где stations - список допустимых идентификаторов станций (list[str]).
   Функция возвращает {returns}.
2. Правило, для которого нет встроенной проверки, оформи как собственную проверку
   с именем, равным идентификатору правила (например T9_consistency_ts).
3. Пропуск (null) считается нарушением только в правилах полноты (T2, T3, T4).
   В остальных правилах строка с пропуском нарушением не считается.
4. В начале кода напиши: {imports}. Больше ничего не импортируй.
5. Верни только код в одном блоке ```python, без пояснений.

Подсказка по синтаксису {lib}:
{hint}
"""

_PANDERA_HINT = """schema = pa.DataFrameSchema(
    {"col": pa.Column(pl.Int64, nullable=False, unique=True, checks=pa.Check.in_range(0, 10))},
    checks=[...],        # проверки всей таблицы
    name="fact_trip")
Собственная проверка столбца: pa.Check(lambda data: data.lazyframe.select(pl.col(data.key) > 0), name="ИМЯ")
Собственная проверка таблицы:  pa.Check(lambda data: data.lazyframe.select(pl.col("a") >= pl.col("b")), name="ИМЯ")"""

_DATAFRAMELY_HINT = """class FactTrip(dy.Schema):
    col = dy.Int64(nullable=False, min=0, max=10)     # primary_key=True задаёт уникальный ключ
    text = dy.String(nullable=True)
    moment = dy.Datetime(nullable=True)

    @dy.rule()
    def ИМЯ(cls) -> pl.Expr:                           # собственное правило, возвращает логическое выражение
        return pl.col("a") >= pl.col("b")"""

SPEC = {
    "pandera": dict(lib="Pandera (модуль pandera.polars)", returns="объект pa.DataFrameSchema с name=\"fact_trip\"",
                    imports="import pandera.polars as pa и import polars as pl", hint=_PANDERA_HINT),
    "dataframely": dict(lib="Dataframely", returns="класс схемы, наследник dy.Schema",
                        imports="import dataframely as dy и import polars as pl", hint=_DATAFRAMELY_HINT),
}
RUNNER = {"pandera": bv_pandera, "dataframely": bv_dataframely}


def build_prompt(tool):
    rules = "\n".join(f"- {r[0]}: {r[4]}" for r in rules_for("T"))
    return _COMMON.format(columns=COLUMNS, rules=rules, **SPEC[tool])


def extract_code(text):
    """Достаёт код из ответа модели: содержимое блока ```python или весь ответ, если блока нет."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", flags=re.S)
    if blocks:
        return max(blocks, key=len).strip()
    return (text or "").strip() if "def build_schema" in (text or "") else ""


def load_t_datasets(work_dir="work"):
    """Таблицы этапа T, сохранённые экспериментом: базовый набор и ветки DDS. Вместе с эталонным ответом."""
    root, out = os.path.join(work_dir, "T"), []
    for name in sorted(os.listdir(root)):
        folder = os.path.join(root, name)
        try:
            frames = {n: pl.read_parquet(os.path.join(folder, f"{n}.parquet")) for n in ("fact_trip", "dim_station")}
        except Exception:
            continue
        out.append((name, frames, bv_reference.counts("T", frames)))
    return out


def evaluate(code, tool, datasets):
    """Выполняет код модели и сверяет результат схемы с эталоном на всех наборах."""
    ids = rule_ids("T")
    res = {"has_code": bool(code), "ran": False, "exact_all": False, "rules_exact": 0,
           "wrong_rules": ids, "unmapped": 0, "error": None}
    if not code:
        res["error"] = "в ответе нет кода"
        return res
    space = {"DURATION_MIN": DURATION_MIN, "DURATION_MAX": DURATION_MAX}
    try:
        exec(code, space)                      # код выполняется в среде ноутбука Colab
        build = space["build_schema"]
    except Exception as exc:
        res["error"] = f"код не выполнился: {exc!r}"[:400]
        return res
    wrong, unmapped = set(), 0
    try:
        for _name, frames, expected in datasets:
            schema = build(frames["dim_station"]["station_id"].to_list())
            counts, native = RUNNER[tool].validate({"fact_trip": schema}, frames, ids)
            unmapped += sum(1 for n in native if not n.get("rule"))
            wrong |= {r for r in ids if int(counts.get(r, 0)) != int(expected.get(r, 0))}
    except Exception as exc:
        res["error"] = f"схема не отработала: {exc!r}"[:400]
        return res
    res.update(ran=True, wrong_rules=sorted(wrong), rules_exact=len(ids) - len(wrong),
               exact_all=not wrong, unmapped=unmapped)
    return res


def make_llm(provider, model, get_api_key):
    """Создаёт подключение к модели. Ключи отдаёт get_api_key из стандартной ячейки курса."""
    if provider == "gigachat":
        from langchain_gigachat import GigaChat
        return GigaChat(credentials=get_api_key("GIGACHAT_CREDENTIALS"), scope="GIGACHAT_API_PERS",
                        model=model, verify_ssl_certs=False)
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model, google_api_key=get_api_key("GOOGLE_API_KEY"))
    raise ValueError(f"неизвестный поставщик: {provider}")


def run_attempts(provider, models, attempts, get_api_key, datasets, done=None, log=print, pause=1.0):
    """Просит каждую модель написать схему для каждого средства attempts раз."""
    out = list(done or [])
    seen = {(a["model"], a["tool"], a["attempt"]) for a in out}
    for model in models:
        try:
            llm = make_llm(provider, model, get_api_key)
        except Exception as exc:
            log(f"{model}: подключение не удалось: {exc!r}")
            continue
        for tool in ("pandera", "dataframely"):
            prompt = build_prompt(tool)
            for attempt in range(1, attempts + 1):
                if (model, tool, attempt) in seen:
                    continue
                rec = {"provider": provider, "model": model, "tool": tool, "attempt": attempt}
                t = time.perf_counter()
                try:
                    answer = llm.invoke(prompt).content
                    rec["answer"] = answer if isinstance(answer, str) else str(answer)
                except Exception as exc:
                    rec["answer"] = ""
                    rec["call_error"] = repr(exc)[:400]
                rec["seconds"] = round(time.perf_counter() - t, 2)
                rec["code"] = extract_code(rec["answer"])
                rec.update(evaluate(rec["code"], tool, datasets))
                out.append(rec)
                log(f"{model} / {tool} / попытка {attempt}: правил точно {rec['rules_exact']} из 9"
                    + (f"; {rec['error']}" if rec["error"] else "")
                    + (f"; ошибка обращения: {rec['call_error']}" if rec.get("call_error") else ""))
                time.sleep(pause)
    return out
