"""Постобработка: сводные таблицы, проверка статистических гипотез, графики."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

TOOLS = ["pandera", "dataframely"]
LABEL = {"pandera": "Pandera", "dataframely": "Dataframely"}
COLOR = {"pandera": "#257de0", "dataframely": "#f47230"}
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


# ---------- сводные таблицы ----------

def detection_table(runs, datasets):
    """По этапам: сколько наборов проверено, в скольких эталон видит нарушения, сколько запусков совпало с эталоном."""
    rows = []
    for stage in STAGES:
        d = datasets[datasets["stage"] == stage]
        row = {"этап": stage, "наборов": len(d),
               "с нарушениями по эталону": int(d["expected"].map(lambda e: bool(e)).sum())}
        for tool in TOOLS:
            r = runs[(runs["stage"] == stage) & (runs["tool"] == tool)]
            row[f"{LABEL[tool]}: запусков"] = len(r)
            row[f"{LABEL[tool]}: совпало с эталоном"] = int(r["match"].sum())
            row[f"{LABEL[tool]}: ошибок запуска"] = int((r["status"] == "ERROR").sum())
        rows.append(row)
    return pd.DataFrame(rows)


def branch_table(datasets):
    """Какие ветки с дефектами видны на каждом этапе (по эталону)."""
    d = datasets[datasets["kind"] == "branch"]
    rows = []
    for stage in STAGES:
        s = d[d["stage"] == stage]
        rows.append({"этап": stage, "веток": len(s),
                     "найдено": int(s["expected"].map(lambda e: bool(e)).sum())})
    return pd.DataFrame(rows)


def median_table(runs, dataset):
    """Медианы показателей по этапам и средствам для одного набора."""
    r = ok_runs(runs)
    r = r[r["dataset"] == dataset]
    cols = [c for c in ("rows_total", "duration_ms", "cpu_ms", "ram_peak_mb", "import_ms", "load_ms") if c in r]
    return r.groupby(["stage", "tool"], sort=False)[cols].median().round(2).reindex(
        [(s, t) for s in STAGES for t in TOOLS]).reset_index()


def volume_table(runs):
    """Медиана времени проверки по объёму данных."""
    r = ok_runs(runs)
    r = r[r["kind"].isin(["base", "volume"])]
    t = r.groupby(["stage", "rows_total", "tool"])["duration_ms"].median().unstack("tool").reset_index()
    t["Pandera / Dataframely"] = (t["pandera"] / t["dataframely"]).round(2)
    t["_order"] = t["stage"].map({"E": 0, "T": 1, "L": 2})
    return t.round(2).sort_values(["_order", "rows_total"]).drop(columns="_order").reset_index(drop=True)


# ---------- гипотезы ----------

def _holm(pvalues):
    """Поправка Холма на множественные сравнения."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def _boot_ci(a, b, n=5000, seed=1):
    """Доверительный интервал 95 % для разности медиан (a - b), бутстреп."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    diffs = [np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b))) for _ in range(n)]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)


def test_baseline(runs, dataset):
    """Гипотеза H0: показатель у Pandera и Dataframely распределён одинаково.

    Критерий Манна - Уитни по повторам одного набора, отдельно для каждого этапа и показателя.
    """
    r = ok_runs(runs)
    r = r[r["dataset"] == dataset]
    rows = []
    for metric in METRICS:
        if metric not in r:
            continue
        for stage in STAGES:
            a = r[(r["stage"] == stage) & (r["tool"] == "pandera")][metric].dropna().to_numpy()
            b = r[(r["stage"] == stage) & (r["tool"] == "dataframely")][metric].dropna().to_numpy()
            if len(a) < 3 or len(b) < 3:
                continue
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            lo, hi = _boot_ci(a, b)
            rows.append({"показатель": metric, "этап": stage, "n": f"{len(a)}/{len(b)}",
                         "медиана Pandera": float(np.median(a)), "медиана Dataframely": float(np.median(b)),
                         "разность медиан": float(np.median(a) - np.median(b)),
                         "ДИ 95 % нижн.": lo, "ДИ 95 % верхн.": hi, "U": float(u), "p": float(p)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p с поправкой Холма"] = _holm(out["p"])
        out["H0 отвергается"] = out["p с поправкой Холма"] < ALPHA
    return out


def test_paired(runs):
    """Гипотеза H0: на одном и том же наборе время проверки двух средств не различается.

    Парный критерий Уилкоксона по медианам времени на каждом наборе (базовый прогон и ветки).
    """
    r = ok_runs(runs)
    r = r[r["kind"].isin(["base", "branch"])]
    rows = []
    for stage in STAGES:
        m = r[r["stage"] == stage].groupby(["dataset", "tool"])["duration_ms"].median().unstack("tool").dropna()
        if len(m) < 6:
            continue
        w, p = stats.wilcoxon(m["pandera"], m["dataframely"])
        rows.append({"этап": stage, "наборов": len(m),
                     "медиана разности, мс": float((m["pandera"] - m["dataframely"]).median()),
                     "Pandera быстрее в наборах": int((m["pandera"] < m["dataframely"]).sum()),
                     "W": float(w), "p": float(p)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p с поправкой Холма"] = _holm(out["p"])
        out["H0 отвергается"] = out["p с поправкой Холма"] < ALPHA
    return out


def test_defect_slowdown(runs, dataset):
    """Гипотеза H0: на ветках с дефектами средство работает так же быстро, как на базовом прогоне."""
    r = ok_runs(runs)
    rows = []
    for stage in STAGES:
        for tool in TOOLS:
            s = r[(r["stage"] == stage) & (r["tool"] == tool)]
            base = s[s["dataset"] == dataset]["duration_ms"].to_numpy()
            # в сравнение идут только ветки, где на этом этапе есть нарушения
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
    """Зависимость времени от объёма: время = a * строк^k, оценка k по медианам в логарифмах."""
    r = ok_runs(runs)
    r = r[r["kind"].isin(["base", "volume"])]
    rows = []
    for stage in STAGES:
        for tool in TOOLS:
            m = r[(r["stage"] == stage) & (r["tool"] == tool)].groupby("rows_total")["duration_ms"].median()
            m = m[m.index > 0]
            if len(m) < 3:
                continue
            fit = stats.linregress(np.log(m.index.to_numpy(float)), np.log(m.to_numpy(float)))
            rows.append({"этап": stage, "средство": LABEL[tool], "точек": len(m),
                         "показатель степени k": float(fit.slope), "R2": float(fit.rvalue ** 2)})
    return pd.DataFrame(rows)


# ---------- графики ----------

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


def _legend(fig):
    handles = [plt.Line2D([0], [0], color=COLOR[t], marker="o", linewidth=2, label=LABEL[t]) for t in TOOLS]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False)


def plot_baseline(runs, dataset, path):
    """Разброс времени проверки по повторам на базовом наборе."""
    r = ok_runs(runs)
    r = r[r["dataset"] == dataset]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=False)
    for ax, stage in zip(axes, STAGES):
        data = [r[(r["stage"] == stage) & (r["tool"] == t)]["duration_ms"].to_numpy() for t in TOOLS]
        box = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False, medianprops={"color": "#222222"})
        for patch, t in zip(box["boxes"], TOOLS):
            patch.set_facecolor(COLOR[t])
            patch.set_alpha(0.55)
            patch.set_edgecolor(COLOR[t])
        for i, (d, t) in enumerate(zip(data, TOOLS), start=1):
            ax.scatter(np.full(len(d), i) + np.linspace(-0.12, 0.12, len(d)), d, s=14, color=COLOR[t], zorder=3)
        ax.set_xticks([1, 2])
        ax.set_xticklabels([LABEL[t] for t in TOOLS])
        _style(ax, f"Этап {stage}", ylabel="время проверки, мс" if stage == "E" else None)
    fig.suptitle("Время проверки на базовом наборе, все повторы", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_volume(runs, path):
    """Время проверки в зависимости от объёма данных, шкалы логарифмические."""
    r = ok_runs(runs)
    r = r[r["kind"].isin(["base", "volume"])]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8))
    for ax, stage in zip(axes, STAGES):
        for t in TOOLS:
            g = r[(r["stage"] == stage) & (r["tool"] == t)].groupby("rows_total")["duration_ms"]
            med, lo, hi = g.median(), g.quantile(0.25), g.quantile(0.75)
            ax.plot(med.index, med.to_numpy(), color=COLOR[t], marker="o", markersize=5, linewidth=2)
            ax.fill_between(med.index, lo.to_numpy(), hi.to_numpy(), color=COLOR[t], alpha=0.18, linewidth=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        _style(ax, f"Этап {stage}", xlabel="строк в проверяемых таблицах",
               ylabel="время проверки, мс" if stage == "E" else None)
    _legend(fig)
    fig.suptitle("Время проверки и объём данных (медиана и межквартильный размах)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_resources(runs, dataset, path):
    """Пик памяти и время импорта библиотеки на базовом наборе."""
    r = ok_runs(runs)
    r = r[r["dataset"] == dataset]
    panels = [(m, t) for m, t in (("ram_peak_mb", "Пик памяти процесса, МБ"), ("import_ms", "Импорт библиотеки, мс"))
              if m in r and r[m].notna().any()]
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.6), squeeze=False)
    width = 0.36
    for ax, (metric, title) in zip(axes[0], panels):
        for k, t in enumerate(TOOLS):
            med = [r[(r["stage"] == s) & (r["tool"] == t)][metric].median() for s in STAGES]
            x = np.arange(len(STAGES)) + (k - 0.5) * (width + 0.03)
            bars = ax.bar(x, med, width=width, color=COLOR[t])
            for b, v in zip(bars, med):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(np.arange(len(STAGES)))
        ax.set_xticklabels([f"Этап {s}" for s in STAGES])
        _style(ax, title)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[t], label=LABEL[t]) for t in TOOLS]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_branches(runs, dataset, path):
    """Отношение времени на ветках с дефектами к времени на базовом наборе."""
    r = ok_runs(runs)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    width = 0.36
    for k, t in enumerate(TOOLS):
        ratio = []
        for s in STAGES:
            q = r[(r["stage"] == s) & (r["tool"] == t)]
            base = q[q["dataset"] == dataset]["duration_ms"].median()
            bad = q[(q["kind"] == "branch") & (q["status"] == "FAIL")]["duration_ms"].median()
            ratio.append(bad / base if base and not np.isnan(bad) else np.nan)
        x = np.arange(len(STAGES)) + (k - 0.5) * (width + 0.03)
        bars = ax.bar(x, ratio, width=width, color=COLOR[t], label=LABEL[t])
        for b, v in zip(bars, ratio):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(1, color="#777777", linewidth=0.8)
    ax.set_xticks(np.arange(len(STAGES)))
    ax.set_xticklabels([f"Этап {s}" for s in STAGES])
    ax.legend(frameon=False, ncol=2, loc="upper right")
    _style(ax, "Время на ветках с дефектами относительно базового набора (1 - без изменений)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------- блок с LLM ----------

def llm_table(attempts):
    """Сводка по попыткам LLM: доля рабочих схем и доля правил, воспроизведённых точно."""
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
    """Гипотеза H0: LLM одинаково хорошо пишет схемы для Pandera и для Dataframely."""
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
    width = 0.36
    for k, t in enumerate(TOOLS):
        vals = [a[(a["model"] == m) & (a["tool"] == t)]["rules_exact"].mean() for m in models]
        x = np.arange(len(models)) + (k - 0.5) * (width + 0.03)
        bars = ax.bar(x, vals, width=width, color=COLOR[t], label=LABEL[t])
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels(models)
    ax.set_ylim(0, 9.8)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    _style(ax, "Схемы, написанные LLM: сколько правил из 9 воспроизведено точно (среднее по попыткам)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return True


def to_records(df):
    """Таблица pandas -> список словарей, пригодный для JSON."""
    return json.loads(df.to_json(orient="records", force_ascii=False))
