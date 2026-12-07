# таблицы, гипотезы и графики по результатам
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

TOOLS = ["pandera", "dataframely", "gx"]
LABEL = {"pandera": "Pandera", "dataframely": "Dataframely", "gx": "Great Expectations"}
SHORT = {"pandera": "Pandera", "dataframely": "Dataframely", "gx": "GX"}
COLOR = {"pandera": "#257de0", "dataframely": "#f47230", "gx": "#1b9e77"}
# пары для попарных сравнений и средства, для которых схемы пишет LLM
PAIRS = [("pandera", "dataframely"), ("gx", "pandera"), ("gx", "dataframely")]
LLM_TOOLS = ["pandera", "dataframely"]
STAGES = ["E", "T", "L"]
METRICS = {"duration_ms": "время проверки, мс", "cpu_ms": "процессорное время, мс",
           "ram_peak_mb": "пик памяти, МБ", "import_ms": "импорт библиотеки, мс"}
ALPHA = 0.05


def load(results_dir="results"):
    with open(os.path.join(results_dir, "runs.json"), encoding="utf-8") as f:
        runs = pd.DataFrame(json.load(f))
    with open(os.path.join(results_dir, "datasets.json"), encoding="utf-8") as f:
        datasets = pd.DataFrame(json.load(f))
    return runs, datasets


def ok_runs(runs):
    return runs[runs["status"] != "ERROR"].copy()


def tools_in(runs):
    # средства, которые есть в результатах (в порядке TOOLS)
    present = set(runs["tool"].unique())
    return [t for t in TOOLS if t in present]


def pairs_in(runs):
    present = tools_in(runs)
    return [(a, b) for a, b in PAIRS if a in present and b in present]


# сводные таблицы

def detection_table(runs, datasets):
    # по этапам: сколько наборов и сколько запусков совпало с эталоном
    rows = []
    for stage in STAGES:
        d = datasets[datasets["stage"] == stage]
        row = {"этап": stage, "наборов": len(d),
               "с нарушениями по эталону": int(d["expected"].map(lambda e: bool(e)).sum())}
        for tool in tools_in(runs):
            r = runs[(runs["stage"] == stage) & (runs["tool"] == tool)]
            row[f"{LABEL[tool]}: запусков"] = len(r)
            row[f"{LABEL[tool]}: совпало с эталоном"] = int(r["match"].sum())
            row[f"{LABEL[tool]}: ошибок запуска"] = int((r["status"] == "ERROR").sum())
        rows.append(row)
    return pd.DataFrame(rows)


def branch_table(datasets):
    # какие ветки видны на каждом этапе
    d = datasets[datasets["kind"] == "branch"]
    rows = []
    for stage in STAGES:
        s = d[d["stage"] == stage]
        rows.append({"этап": stage, "веток": len(s),
                     "найдено": int(s["expected"].map(lambda e: bool(e)).sum())})
    return pd.DataFrame(rows)


def median_table(runs, dataset):
    # медианы по этапам и средствам
    r = ok_runs(runs)
    r = r[r["dataset"] == dataset]
    cols = [c for c in ("rows_total", "duration_ms", "cpu_ms", "ram_peak_mb", "import_ms", "schema_ms",
                        "load_ms", "convert_ms") if c in r]
    return r.groupby(["stage", "tool"], sort=False)[cols].median().round(2).reindex(
        [(s, t) for s in STAGES for t in tools_in(runs)]).reset_index()


def volume_table(runs):
    r = ok_runs(runs)
    r = r[r["kind"].isin(["base", "volume"])]
    t = r.groupby(["stage", "rows_total", "tool"])["duration_ms"].median().unstack("tool").reset_index()
    for a, b in pairs_in(runs):
        t[f"{SHORT[a]} / {SHORT[b]}"] = (t[a] / t[b]).round(2)
    t["_order"] = t["stage"].map({"E": 0, "T": 1, "L": 2})
    return t.round(2).sort_values(["_order", "rows_total"]).drop(columns="_order").reset_index(drop=True)


def convert_table(runs):
    # Great Expectations: какую часть времени проверки занимает перевод таблицы из polars в pandas
    r = ok_runs(runs)
    if "convert_ms" not in r:
        return pd.DataFrame()
    r = r[(r["tool"] == "gx") & r["kind"].isin(["base", "volume"]) & r["convert_ms"].notna()]
    if r.empty:
        return pd.DataFrame()
    t = r.groupby(["stage", "rows_total"])[["duration_ms", "convert_ms"]].median().reset_index()
    t["доля перевода, %"] = (t["convert_ms"] / t["duration_ms"] * 100).round(1)
    t["_order"] = t["stage"].map({"E": 0, "T": 1, "L": 2})
    return t.round(2).sort_values(["_order", "rows_total"]).drop(columns="_order").reset_index(drop=True)


# гипотезы

def _holm(pvalues):
    # поправка Холма
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def _boot_ci(a, b, n=5000, seed=1):
    # бутстреп: интервал 95 % для разности медиан a - b
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    diffs = [np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b))) for _ in range(n)]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)


def test_baseline(runs, dataset):
    # H0: показатель у двух средств распределён одинаково (Манн - Уитни по повторам), все пары средств
    r = ok_runs(runs)
    r = r[r["dataset"] == dataset]
    rows = []
    for metric in METRICS:
        if metric not in r:
            continue
        for stage in STAGES:
            for ta, tb in pairs_in(runs):
                a = r[(r["stage"] == stage) & (r["tool"] == ta)][metric].dropna().to_numpy()
                b = r[(r["stage"] == stage) & (r["tool"] == tb)][metric].dropna().to_numpy()
                if len(a) < 3 or len(b) < 3:
                    continue
                u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
                lo, hi = _boot_ci(a, b)
                rows.append({"показатель": metric, "этап": stage, "пара": f"{SHORT[ta]} - {SHORT[tb]}",
                             "n": f"{len(a)}/{len(b)}",
                             "медиана первого": float(np.median(a)), "медиана второго": float(np.median(b)),
                             "разность медиан": float(np.median(a) - np.median(b)),
                             "отношение медиан": float(np.median(a) / np.median(b)) if np.median(b) else None,
                             "ДИ 95 % нижн.": lo, "ДИ 95 % верхн.": hi, "U": float(u), "p": float(p)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p с поправкой Холма"] = _holm(out["p"])
        out["H0 отвергается"] = out["p с поправкой Холма"] < ALPHA
    return out


def test_paired(runs):
    # H0: на одном наборе время двух средств не различается (Уилкоксон по медианам наборов), все пары
    r = ok_runs(runs)
    r = r[r["kind"].isin(["base", "branch"])]
    rows = []
    for stage in STAGES:
        m = r[r["stage"] == stage].groupby(["dataset", "tool"])["duration_ms"].median().unstack("tool")
        for ta, tb in pairs_in(runs):
            q = m[[ta, tb]].dropna()
            if len(q) < 6:
                continue
            w, p = stats.wilcoxon(q[ta], q[tb])
            rows.append({"этап": stage, "пара": f"{SHORT[ta]} - {SHORT[tb]}", "наборов": len(q),
                         "медиана разности, мс": float((q[ta] - q[tb]).median()),
                         "первое быстрее в наборах": int((q[ta] < q[tb]).sum()),
                         "W": float(w), "p": float(p)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p с поправкой Холма"] = _holm(out["p"])
        out["H0 отвергается"] = out["p с поправкой Холма"] < ALPHA
    return out


def test_defect_slowdown(runs, dataset):
    # H0: на ветках с дефектами время такое же, как на базе
    r = ok_runs(runs)
    rows = []
    for stage in STAGES:
        for tool in tools_in(runs):
            s = r[(r["stage"] == stage) & (r["tool"] == tool)]
            base = s[s["dataset"] == dataset]["duration_ms"].to_numpy()
            # берём только ветки, где на этом этапе есть нарушения
            bad = s[(s["kind"] == "branch") & (s["status"] == "FAIL")]["duration_ms"].to_numpy()
            if len(base) < 3 or len(bad) < 3:
                continue
            u, p = stats.mannwhitneyu(bad, base, alternative="two-sided")
            rows.append({"этап": stage, "средство": LABEL[tool], "n веток/базы": f"{len(bad)}/{len(base)}",
                         "медиана на базе, мс": float(np.median(base)),
                         "медиана на ветках, мс": float(np.median(bad)),
                         "изменение, %": float((np.median(bad) / np.median(base) - 1) * 100),
                         "U": float(u), "p": float(p)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p с поправкой Холма"] = _holm(out["p"])
        out["H0 отвергается"] = out["p с поправкой Холма"] < ALPHA
    return out


def fit_volume(runs):
    # время = a * строк^k, k ищем по медианам в логарифмах
    r = ok_runs(runs)
    r = r[r["kind"].isin(["base", "volume"])]
    rows = []
    for stage in STAGES:
        for tool in tools_in(runs):
            m = r[(r["stage"] == stage) & (r["tool"] == tool)].groupby("rows_total")["duration_ms"].median()
            m = m[m.index > 0]
            if len(m) < 3:
                continue
            fit = stats.linregress(np.log(m.index.to_numpy(float)), np.log(m.to_numpy(float)))
            rows.append({"этап": stage, "средство": LABEL[tool], "точек": len(m),
                         "показатель степени k": float(fit.slope), "R2": float(fit.rvalue ** 2)})
    return pd.DataFrame(rows)


# графики

def _style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, fontsize=11, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _bar_x(n_groups, k, n_tools):
    # положение столбцов k-го средства из n_tools в каждой группе
    width = 0.78 / n_tools - 0.03
    return np.arange(n_groups) + (k - (n_tools - 1) / 2) * (width + 0.03), width


def _legend(fig, tools):
    handles = [plt.Line2D([0], [0], color=COLOR[t], marker="o", linewidth=2, label=LABEL[t]) for t in tools]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.99, 0.93), ncol=len(tools), frameon=False)


def plot_baseline(runs, dataset, path):
    r = ok_runs(runs)
    r = r[r["dataset"] == dataset]
    tools = tools_in(runs)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=False)
    for ax, stage in zip(axes, STAGES):
        data = [r[(r["stage"] == stage) & (r["tool"] == t)]["duration_ms"].to_numpy() for t in tools]
        box = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False, medianprops={"color": "#222222"})
        for patch, t in zip(box["boxes"], tools):
            patch.set_facecolor(COLOR[t])
            patch.set_alpha(0.55)
            patch.set_edgecolor(COLOR[t])
        for i, (d, t) in enumerate(zip(data, tools), start=1):
            ax.scatter(np.full(len(d), i) + np.linspace(-0.12, 0.12, len(d)), d, s=14, color=COLOR[t], zorder=3)
        ax.set_xticks(range(1, len(tools) + 1))
        ax.set_xticklabels([SHORT[t] for t in tools])
        # средства различаются на порядки, поэтому шкала логарифмическая
        ax.set_yscale("log")
        _style(ax, f"Этап {stage}", ylabel="время проверки, мс" if stage == "E" else None)
    fig.suptitle("Время проверки на базовом наборе, все повторы (логарифмическая шкала)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_volume(runs, path):
    r = ok_runs(runs)
    r = r[r["kind"].isin(["base", "volume"])]
    tools = tools_in(runs)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8))
    for ax, stage in zip(axes, STAGES):
        for t in tools:
            g = r[(r["stage"] == stage) & (r["tool"] == t)].groupby("rows_total")["duration_ms"]
            med, lo, hi = g.median(), g.quantile(0.25), g.quantile(0.75)
            ax.plot(med.index, med.to_numpy(), color=COLOR[t], marker="o", markersize=5, linewidth=2)
            ax.fill_between(med.index, lo.to_numpy(), hi.to_numpy(), color=COLOR[t], alpha=0.18, linewidth=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        _style(ax, f"Этап {stage}", xlabel="строк в проверяемых таблицах",
               ylabel="время проверки, мс" if stage == "E" else None)
    _legend(fig, tools)
    fig.suptitle("Время проверки и объём данных (медиана и межквартильный размах)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_resources(runs, dataset, path):
    r = ok_runs(runs)
    r = r[r["dataset"] == dataset]
    tools = tools_in(runs)
    panels = [(m, t) for m, t in (("ram_peak_mb", "Пик памяти процесса, МБ"), ("import_ms", "Импорт библиотеки, мс"))
              if m in r and r[m].notna().any()]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 3.6), squeeze=False)
    for ax, (metric, title) in zip(axes[0], panels):
        for k, t in enumerate(tools):
            med = [r[(r["stage"] == s) & (r["tool"] == t)][metric].median() for s in STAGES]
            x, width = _bar_x(len(STAGES), k, len(tools))
            bars = ax.bar(x, med, width=width, color=COLOR[t])
            for b, v in zip(bars, med):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(np.arange(len(STAGES)))
        ax.set_xticklabels([f"Этап {s}" for s in STAGES])
        _style(ax, title)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[t], label=LABEL[t]) for t in tools]
    fig.legend(handles=handles, loc="upper right", ncol=len(tools), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_branches(runs, dataset, path):
    r = ok_runs(runs)
    tools = tools_in(runs)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for k, t in enumerate(tools):
        ratio = []
        for s in STAGES:
            q = r[(r["stage"] == s) & (r["tool"] == t)]
            base = q[q["dataset"] == dataset]["duration_ms"].median()
            bad = q[(q["kind"] == "branch") & (q["status"] == "FAIL")]["duration_ms"].median()
            ratio.append(bad / base if base and not np.isnan(bad) else np.nan)
        x, width = _bar_x(len(STAGES), k, len(tools))
        bars = ax.bar(x, ratio, width=width, color=COLOR[t], label=LABEL[t])
        for b, v in zip(bars, ratio):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(1, color="#777777", linewidth=0.8)
    ax.set_xticks(np.arange(len(STAGES)))
    ax.set_xticklabels([f"Этап {s}" for s in STAGES])
    ax.set_ylim(top=ax.get_ylim()[1] * 1.18)
    ax.legend(frameon=False, ncol=len(tools), loc="upper left")
    _style(ax, "Время на ветках с дефектами относительно базового набора")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# блок с LLM

def llm_table(attempts):
    a = pd.DataFrame(attempts)
    if a.empty:
        return a
    g = a.groupby(["model", "tool"], sort=False)
    return pd.DataFrame({
        "попыток": g.size(),
        "код получен": g["has_code"].sum(),
        "схема выполнилась": g["ran"].sum(),
        "все правила точно": g["exact_all"].sum(),
        "среднее число точных правил из 9": g["rules_exact"].mean().round(2),
    }).reset_index()


def test_llm(attempts):
    # H0: LLM одинаково пишет схемы для обоих средств (Фишер)
    a = pd.DataFrame(attempts)
    if a.empty or a["tool"].nunique() < 2:
        return {}
    p_, d_ = a[a["tool"] == "pandera"], a[a["tool"] == "dataframely"]
    table = [[int(p_["exact_all"].sum()), int((~p_["exact_all"]).sum())],
             [int(d_["exact_all"].sum()), int((~d_["exact_all"]).sum())]]
    out = {"таблица (точно / не точно)": {"pandera": table[0], "dataframely": table[1]},
           "Фишер, p": float(stats.fisher_exact(table)[1])}
    x, y = p_["rules_exact"].to_numpy(float), d_["rules_exact"].to_numpy(float)
    if len(x) >= 3 and len(y) >= 3 and (np.ptp(np.concatenate([x, y])) > 0):
        u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
        out["Манн - Уитни по числу точных правил"] = {"U": float(u), "p": float(p)}
    out["среднее число точных правил"] = {"pandera": float(x.mean()) if len(x) else None,
                                          "dataframely": float(y.mean()) if len(y) else None}
    return out


def plot_llm(attempts, path):
    a = pd.DataFrame(attempts)
    if a.empty:
        return False
    models = list(dict.fromkeys(a["model"]))
    fig, ax = plt.subplots(figsize=(max(6, 2.2 * len(models) + 2), 3.6))
    for k, t in enumerate(LLM_TOOLS):
        vals = [a[(a["model"] == m) & (a["tool"] == t)]["rules_exact"].mean() for m in models]
        x, width = _bar_x(len(models), k, len(LLM_TOOLS))
        bars = ax.bar(x, vals, width=width, color=COLOR[t], label=LABEL[t])
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels(models)
    ax.set_ylim(0, 9.8)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    _style(ax, "Схемы от LLM: точных правил из 9 (среднее по попыткам)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return True


def to_records(df):
    # чтобы таблицу можно было положить в json
    return json.loads(df.to_json(orient="records", force_ascii=False))
