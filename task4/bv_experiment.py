"""Эксперимент: наборы данных, ветки с дефектами, повторные запуски средств, запись в JSON."""
import json
import os
import shutil
import time

import bv_pipeline as bp
import bv_reference
from bv_rules import COUNTED
from bv_worker import run_worker

TOOLS = ["pandera", "dataframely"]

# 8 веток STG (этап E): (имя, действия, сколько записей портить)
STG_BRANCHES = [
    ("stg_drop_key_trips", ["drop_key_trips"], 1),
    ("stg_drop_field_trip_id", ["drop_field_trip_id"], 5),
    ("stg_drop_field_departure", ["drop_field_departure"], 5),
    ("stg_nonnumeric_trip_id", ["nonnumeric_trip_id"], 5),
    ("stg_duplicate_first", ["duplicate_first"], 5),
    ("stg_duration_out_of_range", ["duration_out_of_range"], 5),
    ("stg_combo_fields", ["drop_field_trip_id", "drop_field_departure"], 5),
    ("stg_combo_values", ["nonnumeric_trip_id", "duplicate_first", "duration_out_of_range"], 5),
]
# 21 ветка DDS (этапы T и L): 7 видов дефектов по 1, 10 и 100 поездок
DDS_BRANCHES = [(f"dds_{action}_{n}", [action], n) for action in bp.DDS_ACTIONS for n in (1, 10, 100)]


class Experiment:
    def __init__(self, work_dir="work", results_dir="results", log=print):
        self.work_dir, self.results_dir, self.log = work_dir, results_dir, log
        os.makedirs(work_dir, exist_ok=True)
        os.makedirs(results_dir, exist_ok=True)
        self.runs_path = os.path.join(results_dir, "runs.json")
        self.datasets_path = os.path.join(results_dir, "datasets.json")
        self.runs = self._load(self.runs_path, [])
        self.datasets = self._load(self.datasets_path, [])
        self._done = {(r["dataset"], r["stage"], r["tool"], r["repeat"]) for r in self.runs}
        self.started = time.time()

    @staticmethod
    def _load(path, default):
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        return default

    def save(self):
        for path, data in ((self.runs_path, self.runs), (self.datasets_path, self.datasets)):
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=1)
            os.replace(path + ".tmp", path)

    def folder(self, dataset, stage):
        return os.path.join(self.work_dir, stage, dataset)

    def check(self, dataset, kind, stage, frames, repeats, info=None, keep=False):
        """Проверяет таблицы этапа обоими средствами repeats раз и сверяет результат с эталоном."""
        todo = [(tool, rep) for rep in range(1, repeats + 1) for tool in TOOLS
                if (dataset, stage, tool, rep) not in self._done]
        if not todo:
            return
        folder = self.folder(dataset, stage)
        os.makedirs(folder, exist_ok=True)
        for name, df in frames.items():
            df.write_parquet(os.path.join(folder, f"{name}.parquet"))
        expected = bv_reference.counts(stage, frames)
        rows_total = sum(frames[n].height for n in COUNTED[stage])
        self.datasets = [d for d in self.datasets if (d["dataset"], d["stage"]) != (dataset, stage)]
        self.datasets.append(dict(info or {}, dataset=dataset, kind=kind, stage=stage,
                                  rows_total=rows_total, expected=expected))
        last = {}
        for tool, rep in todo:
            res = run_worker(stage, tool, folder)
            res.update(dataset=dataset, kind=kind, repeat=rep,
                       match=(res.get("status") != "ERROR" and res.get("counts") == expected))
            self.runs.append(res)
            self._done.add((dataset, stage, tool, rep))
            last[tool] = res
        self.save()
        if not keep:
            shutil.rmtree(folder, ignore_errors=True)
        parts = []
        for tool in TOOLS:
            r = last.get(tool)
            if r:
                mark = "ошибка" if r["status"] == "ERROR" else ("совпало" if r["match"] else "НЕ СОВПАЛО")
                parts.append(f"{tool} {r.get('duration_ms', 0):.1f} мс, {mark}")
        self.log(f"[{time.time() - self.started:6.0f} с] {stage} {dataset}: строк {rows_total}, "
                 f"нарушений по эталону {sum(expected.values())}; " + "; ".join(parts))

    def run_pipeline(self, dataset, kind, trips, stations, repeats, page_size=20000, keep_t=False):
        """Прогоняет набор поездок через все три слоя и проверяет каждый этап."""
        pages = bp.make_stg(trips, page_size)
        stg = bp.stg_frames(pages)
        self.check(dataset, kind, "E", stg, repeats, {"trips": trips.height})
        dds = bp.build_dds(stg["records"], stations)
        self.check(dataset, kind, "T", bp.dds_frames(dds), repeats, {"trips": trips.height}, keep=keep_t)
        mart = bp.build_mart(dds["fact_trip"], dds["dim_date"])
        self.check(dataset, kind, "L", mart, repeats, {"trips": trips.height})
        return pages, dds

    def run_branches(self, pages, dds, repeats):
        """Ветки с дефектами: 8 веток STG проверяются на этапе E, 21 ветка DDS - на этапах T и L."""
        for name, actions, count in STG_BRANCHES:
            frames = bp.stg_frames(bp.mutate_stg(pages, actions, count, seed=name))
            self.check(name, "branch", "E", frames, repeats, {"actions": actions, "count": count})
        for name, actions, count in DDS_BRANCHES:
            fact = bp.mutate_dds(dds["fact_trip"], actions, count, seed=name)
            branch = dict(dds, fact_trip=fact)
            info = {"actions": actions, "count": count}
            self.check(name, "branch", "T", bp.dds_frames(branch), repeats, info, keep=True)
            self.check(name, "branch", "L", bp.build_mart(fact, dds["dim_date"]), repeats, info)
