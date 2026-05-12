"""
RunLogger — persists training artefacts to logs/ for later analysis.

Files written:
  logs/hyperparams.json       — all hyperparameters and run metadata
  logs/checks.json            — assertions / sanity checks
  logs/training_history.json  — per-step losses, eval PPL, R values
  logs/generations.jsonl      — every generated string (captions, VQA, baselines)
"""
import os
import json
import time
from datetime import datetime, timezone


class RunLogger:

    def __init__(self, log_dir: str = "logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.hyperparams: dict = {}
        self.checks: list = []
        self.training: dict = {}
        self._run_start = datetime.now(timezone.utc).isoformat()
        self._gen_path = os.path.join(log_dir, "generations.jsonl")
        self._gen_file = open(self._gen_path, "w", encoding="utf-8")

    # ── Hyperparameters ───────────────────────────────────────────────────────

    def log_hyperparams(self, **kwargs) -> None:
        self.hyperparams.update(kwargs)

    # ── Assertions / checks ───────────────────────────────────────────────────

    def log_check(self, name: str, value, passed: bool, expected=None, **extra) -> None:
        entry = {"name": name, "value": value, "passed": passed}
        if expected is not None:
            entry["expected"] = expected
        entry.update(extra)
        self.checks.append(entry)

    # ── Training steps ────────────────────────────────────────────────────────

    def log_step(self, phase: str, step: int, **metrics) -> None:
        bucket = self.training.setdefault(phase, {"steps": [], "evals": [], "summary": {}})
        bucket["steps"].append({"step": step, **metrics})

    def log_eval(self, phase: str, step: int, **metrics) -> None:
        bucket = self.training.setdefault(phase, {"steps": [], "evals": [], "summary": {}})
        bucket["evals"].append({"step": step, **metrics})

    def log_phase_summary(self, phase: str, **metrics) -> None:
        bucket = self.training.setdefault(phase, {"steps": [], "evals": [], "summary": {}})
        bucket["summary"].update(metrics)

    # ── Generations ───────────────────────────────────────────────────────────

    def log_generation(self, source: str, **fields) -> None:
        record = {"source": source, "ts": time.time(), **fields}
        self._gen_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._gen_file.flush()

    # ── Persist ───────────────────────────────────────────────────────────────

    def save(self) -> None:
        self.hyperparams["run_start"] = self._run_start
        self.hyperparams["run_end"] = datetime.now(timezone.utc).isoformat()

        def _write(name: str, obj) -> None:
            path = os.path.join(self.log_dir, name)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(obj, f, indent=2, default=str)
            print(f"Saved → {path}")

        _write("hyperparams.json", self.hyperparams)
        _write("checks.json", self.checks)
        _write("training_history.json", self.training)
        if not self._gen_file.closed:
            self._gen_file.close()
        print(f"Saved → {self._gen_path}")

    def __del__(self):
        try:
            if not self._gen_file.closed:
                self._gen_file.close()
        except Exception:
            pass
