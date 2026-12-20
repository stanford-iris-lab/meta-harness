import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import benchmark as b

class CoverageTest(unittest.TestCase):
 def setUp(self):
  self.ds=['d1','d2','d3']; self.model='unit-model'
  self.results={(self.model,d,'A'):{'accuracy':.8,'memory_context_chars':100} for d in self.ds[:2]}
  self.results.update({(self.model,d,'B'):{'accuracy':.75,'memory_context_chars':100} for d in self.ds})
 def test_partial_never_gets_overall_score(self):
  self.assertEqual(b.comparison_score(self.results,self.model,'A',self.ds),(None,2))
  self.assertEqual(b.comparison_score(self.results,self.model,'B',self.ds),(75,3))
 def test_invalid_values_and_zero(self):
  for value in [None, float('nan'),float('inf'),-0.1,1.1,True,'0.8']:
   with self.subTest(value=value):
    self.results[(self.model,'d3','A')]={'accuracy':value}
    self.assertEqual(b.comparison_score(self.results,self.model,'A',self.ds),(None,2))
  self.results[(self.model,'d3','A')]={'accuracy':0}
  self.assertEqual(b.comparison_score(self.results,self.model,'A',self.ds)[1],3)
 def test_real_loader_missing_null_and_counts(self):
  with tempfile.TemporaryDirectory() as td, patch.object(b,'SEEDS',[42]):
   root=Path(td)
   for dataset, value in [('d1',{'accuracy':.8}),('d2',{'accuracy':.8}),('d3',{'accuracy':None})]:
    file=b.run_dir(root,dataset,'A',self.model,42)/'val.json'
    file.parent.mkdir(parents=True,exist_ok=True);file.write_text(json.dumps(value))
   results=b.load_results(root)
   self.assertEqual(b.comparison_score(results,self.model,'A',self.ds),(None,2))
   file.write_text(json.dumps({'accuracy':None,'correct':8,'total':10}))
   results=b.load_results(root)
   self.assertAlmostEqual(b.comparison_score(results,self.model,'A',self.ds)[0],80)
   file.unlink()
   self.assertEqual(b.comparison_score(b.load_results(root),self.model,'A',self.ds),(None,2))

 def test_table_and_frontier_exclude_partial(self):
  with tempfile.TemporaryDirectory() as td, patch.object(b,'DATASETS',self.ds), patch.object(b,'MODELS',[{'model':self.model}]),patch.object(b,'load_results',return_value=self.results):
   path=Path(td); o=io.StringIO()
   with contextlib.redirect_stdout(o):
    b.print_results(self.results)
    b.print_frontier(path,path,model_filter=self.model)
   table=o.getvalue(); self.assertIn('2/3',table); self.assertIn('excluded from aggregate frontier (2/3 datasets)',table)
   frontier=json.loads((path/'frontier_val.json').read_text())
   self.assertEqual([x['system'] for x in frontier['_pareto']],['B'])
   self.assertEqual(frontier['d1']['best_system'],'A')
 def test_multiple_models_refused_without_filter(self):
  self.results[('another','d1','A')]={'accuracy':.99}
  with tempfile.TemporaryDirectory() as td, patch.object(b,'DATASETS',self.ds),patch.object(b,'load_results',return_value=self.results):
   path=Path(td);o=io.StringIO()
   with contextlib.redirect_stdout(o): b.print_frontier(path,path)
   self.assertIn('Multiple models',o.getvalue());self.assertFalse((path/'frontier_val.json').exists())
 def test_empty_frontier(self):
  self.results={k:v for k,v in self.results.items() if k[2]=='A'}
  with tempfile.TemporaryDirectory() as td, patch.object(b,'DATASETS',self.ds),patch.object(b,'load_results',return_value=self.results):
   path=Path(td)
   with contextlib.redirect_stdout(io.StringIO()): b.print_frontier(path,path,model_filter=self.model)
   self.assertEqual(json.loads((path/'frontier_val.json').read_text())['_pareto'],[])
