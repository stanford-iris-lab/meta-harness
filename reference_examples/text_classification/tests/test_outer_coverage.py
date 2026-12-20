"""Offline characterization of run_evolve with subprocess and proposer stubbed."""
import argparse, contextlib, io, json, subprocess, sys, tempfile, types, unittest
from pathlib import Path
from unittest.mock import patch

sys.modules.setdefault("claude_wrapper", types.ModuleType("claude_wrapper"))
import meta_harness as mh
import benchmark

class OuterLoopTest(unittest.TestCase):
 def run_case(self, fresh=False, make_partial=True, returncode=1):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td)
   cfg=root/"config.yaml"
   cfg.write_text("datasets: [d1, d2, d3]\nmodels:\n  - model: unit-model\nmemory_systems:\n  baselines: []\n")
   logs=root/"logs"/"trial"
   for ds,value in [("d1",.8),("d2",.8),("d3",.99)]:
    if ds=="d3" and make_partial: continue
    p=benchmark.run_dir(logs,ds,"A","unit-model",42)/"val.json"
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps({"accuracy":value,"memory_context_chars":100}))
   def proposer(*a,**k):
    mh.PENDING_EVAL.write_text(json.dumps({"candidates":[{"name":"A"}]}))
    return True
   calls=[]
   def fail(args):
    calls.append(args)
    return subprocess.CompletedProcess(args,returncode,"","simulated failure")
   a=argparse.Namespace(model="unit-model",run_name="trial",fresh=fresh,skip_baseline=True,iterations=1,propose_timeout=1,test=False)
   out=io.StringIO()
   with patch.object(mh,"EVOLVE_DIR",root),patch.object(mh,"AGENTS_DIR",root/"agents"),patch.object(mh,"CONFIG_PATH",cfg),patch.object(mh,"propose_claude",proposer),patch.object(mh,"validate_candidates",side_effect=lambda x:x),patch.object(mh,"run_benchmark",side_effect=fail),patch.object(benchmark,"SEEDS",[42]),contextlib.redirect_stdout(out):
    mh.run_evolve(a)
   summary=json.loads((logs/"evolution_summary.jsonl").read_text().splitlines()[-1])
   return out.getvalue(),summary,calls

 def test_summary_distinguishes_unscored_from_zero(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td)
   with patch.object(mh,'FRONTIER_VAL',root/'frontier.json'),patch.object(mh,'EVOLUTION_SUMMARY',root/'summary.jsonl'):
    mh.update_evolution_summary(1,[{'name':'missing'},{'name':'zero'}],{'zero':0})
   a,b=[json.loads(x) for x in (root/'summary.jsonl').read_text().splitlines()]
   self.assertIsNone(a['avg_val']);self.assertEqual(a['outcome'],'unscored')
   self.assertEqual(b['avg_val'],0);self.assertEqual(b['outcome'],'0.0%')

 def baseline_case(self, returncode):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);cfg=root/'config.yaml'
   cfg.write_text('datasets: [d1, d2, d3]\nmodels:\n  - model: unit-model\nmemory_systems:\n  baselines: [A]\n')
   logs=root/'logs'/'trial'
   for ds in ('d1','d2'):
    p=benchmark.run_dir(logs,ds,'A','unit-model',42)/'val.json'
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps({'accuracy':.8}))
   calls=[]
   def run(args):
    calls.append(args);return subprocess.CompletedProcess(args,returncode,'','failure')
   a=argparse.Namespace(model='unit-model',run_name='trial',fresh=False,skip_baseline=False,iterations=0,propose_timeout=1,test=False)
   out=io.StringIO()
   with patch.object(mh,'EVOLVE_DIR',root),patch.object(mh,'AGENTS_DIR',root/'agents'),patch.object(mh,'CONFIG_PATH',cfg),patch.object(mh,'run_benchmark',side_effect=run),patch.object(benchmark,'SEEDS',[42]),contextlib.redirect_stdout(out):mh.run_evolve(a)
   return out.getvalue(),calls

 def test_partial_baseline_excluded(self):
  out,calls=self.baseline_case(0)
  self.assertIn('excluded (2/3 datasets)',out)
  self.assertNotIn('avg_val=',out)

 def test_success_with_partial_results_is_not_scored(self):
  out,summary,calls=self.run_case(returncode=0,make_partial=True)
  self.assertIn("excluded (2/3 datasets)",out)
  self.assertNotIn("avg_val=",out)
  self.assertIn(["--frontier","--model","unit-model"],calls)

 def test_success_preserves_existing_flow(self):
  out,summary,calls=self.run_case(returncode=0,make_partial=False)
  self.assertIn("avg_val=",out)
  self.assertIn(["--frontier","--model","unit-model"],calls)

if __name__=="__main__":unittest.main()
