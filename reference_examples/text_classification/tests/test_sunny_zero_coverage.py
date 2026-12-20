"""Issue #19: valid zero accuracy is not a missing dataset."""
import argparse
import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import benchmark as b
import test_outer_coverage  # provides a stub for the external proposer import
import meta_harness as mh


class SunnyZeroCoverageTest(unittest.TestCase):
    datasets = ["d1", "d2", "d3"]
    model = "unit-model"

    def write(self, root, dataset, system, value, seed=42):
        path = b.run_dir(root, dataset, system, self.model, seed) / "val.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def test_loader_table_frontier_and_selection(self):
        variants = [
            ("missing", None, 2),
            ("null", {"accuracy": None}, 2),
            ("empty", {"accuracy": None, "correct": 0, "total": 0}, 2),
            ("zero", {"accuracy": None, "correct": 0, "total": 10}, 3),
        ]
        for name, value, coverage in variants:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                cfg = root / "config.yaml"
                cfg.write_text("datasets: [d1, d2, d3]\nmodels:\n  - model: unit-model\nmemory_systems:\n  baselines: []\n")
                logs = root / "logs" / "trial"
                for dataset in self.datasets[:2]:
                    self.write(logs, dataset, "A", {"accuracy": .8, "memory_context_chars": 100})
                for dataset in self.datasets:
                    self.write(logs, dataset, "B", {"accuracy": .75, "memory_context_chars": 100})
                if value is not None:
                    self.write(logs, "d3", "A", {**value, "memory_context_chars": 100})

                def propose(*args, **kwargs):
                    mh.PENDING_EVAL.write_text(json.dumps({"candidates": [{"name": "A"}, {"name": "B"}]}))
                    return True

                def benchmark_worker(args):
                    # Run actual frontier code, but no model/benchmark workers.
                    if "--frontier" in args:
                        b.print_frontier(logs, logs, model_filter=self.model)
                    return subprocess.CompletedProcess(args, 0, "", "")

                out = io.StringIO()
                args = argparse.Namespace(model=self.model, run_name="trial", fresh=False,
                    skip_baseline=True, iterations=1, propose_timeout=1, test=False)
                with (
                    patch.object(b, "SEEDS", [42]), patch.object(b, "DATASETS", self.datasets),
                    patch.object(b, "MODELS", [{"model": self.model}]),
                    patch.object(mh, "EVOLVE_DIR", root), patch.object(mh, "AGENTS_DIR", root / "agents"),
                    patch.object(mh, "CONFIG_PATH", cfg), patch.object(mh, "propose_claude", propose),
                    patch.object(mh, "validate_candidates", side_effect=lambda x: x),
                    patch.object(mh, "run_benchmark", side_effect=benchmark_worker),
                    contextlib.redirect_stdout(out),
                ):
                    results = b.load_results(logs)
                    score, count = b.comparison_score(results, self.model, "A", self.datasets)
                    self.assertEqual(count, coverage)
                    if coverage == 3:
                        self.assertEqual(results[(self.model, "d3", "A")]["accuracy"], 0)
                        self.assertAlmostEqual(score, 160 / 3)
                    else:
                        self.assertIsNone(score)
                    self.assertEqual(b.comparison_score(results,self.model,"B",self.datasets), (75,3))
                    b.print_results(results)
                    table = out.getvalue()
                    row = next(line.split() for line in table.splitlines() if line.split() and line.split()[0] == "A")
                    self.assertEqual(row[1:6], ["80.0", "80.0", "0.0" if coverage==3 else "-", "53.3" if coverage==3 else "-", f"{coverage}/3"])
                    mh.run_evolve(args)
                frontier = json.loads((logs/"frontier_val.json").read_text())
                self.assertEqual([x["system"] for x in frontier["_pareto"]], ["B"])
                self.assertEqual(frontier["d1"]["best_system"], "A")
                summary = {r["system"]:r for r in map(json.loads,(logs/"evolution_summary.jsonl").read_text().splitlines())}
                self.assertEqual(summary["A"]["avg_val"], 53.3 if coverage==3 else None)
                self.assertEqual(summary["B"]["avg_val"], 75)

    def test_zero_total_in_any_required_seed_is_not_coverage(self):
        with tempfile.TemporaryDirectory() as td, patch.object(b,"SEEDS",[42,123]):
            root=Path(td)
            self.write(root,"d3","A",{"accuracy":None,"correct":0,"total":0},42)
            self.write(root,"d3","A",{"accuracy":None,"correct":0,"total":10},123)
            self.assertNotIn((self.model,"d3","A"),b.load_results(root))
            self.write(root,"d3","A",{"accuracy":None,"correct":0,"total":10},42)
            self.assertEqual(b.load_results(root)[(self.model,"d3","A")]["accuracy"],0)

    def test_valid_zero_candidate_can_be_pareto_optimal(self):
        with tempfile.TemporaryDirectory() as td, patch.object(b,"SEEDS",[42]), patch.object(b,"DATASETS",self.datasets):
            root=Path(td)
            for d in self.datasets:
                self.write(root,d,"A",{"accuracy":None,"correct":0,"total":10,"memory_context_chars":50})
                self.write(root,d,"B",{"accuracy":.75,"memory_context_chars":100})
            with contextlib.redirect_stdout(io.StringIO()):
                b.print_frontier(root,root,model_filter=self.model)
            frontier=json.loads((root/"frontier_val.json").read_text())["_pareto"]
            scores={r["system"]:r["val_accuracy"] for r in frontier}
            self.assertEqual(scores,{"A":0.0,"B":75.0})
