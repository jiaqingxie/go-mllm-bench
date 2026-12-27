import copy
import unittest
import tempfile
from pathlib import Path
import engine_eval as e

class EngineTests(unittest.TestCase):
    def fixture(self, forced=None):
        q={'id':'sample','moves':[['B','D4']],'maxVisits':64}
        if forced:q['allowMoves']=[{'player':'W','moves':[forced],'untilDepth':1}]
        r={'id':'sample','turnNumber':1,'isDuringSearch':False,
           'rootInfo':{'visits':64,'currentPlayer':'W'},
           'moveInfos':[{'move':'Q16','visits':63,'order':0,'winrate':.7,'scoreLead':3.0}]}
        return q,r

    def test_perspective_and_signed_gaps(self):
        ref={'winrate':.8,'scoreLead':4};chosen={'winrate':.7,'scoreLead':2}
        self.assertAlmostEqual(e.mover_gaps(ref,chosen,'B')[0],10)
        self.assertEqual(e.mover_gaps(ref,chosen,'B')[1],2)
        self.assertAlmostEqual(e.mover_gaps(ref,chosen,'W')[0],-10)
        self.assertEqual(e.mover_gaps(ref,chosen,'W')[1],-2)
        self.assertEqual(e.mover_gaps(ref,ref,'W'),(0,0))

    def test_root_restriction_cannot_silently_fail(self):
        q,r=self.fixture('Q16');e.verify_result(q,r)
        bad=copy.deepcopy(r);bad['moveInfos'][0]['move']='D16'
        with self.assertRaises(ValueError):e.verify_result(q,bad)
        bad=copy.deepcopy(r);bad['moveInfos'].append({'move':'D16','visits':1,'order':1,'winrate':.6,'scoreLead':1})
        with self.assertRaises(ValueError):e.verify_result(q,bad)
        bad=copy.deepcopy(r);bad['moveInfos'][0]['visits']=0
        with self.assertRaises(ValueError):e.verify_result(q,bad)

    def test_exact_join_and_budget(self):
        q,r=self.fixture();self.assertEqual(len(e.completed_results([q],[r])),1)
        for rows in [[],[r,r],[dict(r,id='other')],[dict(r,warning='rules changed')]]:
            with self.assertRaises(ValueError):e.completed_results([q],rows)
        bad=copy.deepcopy(r);bad['rootInfo']['visits']=16
        with self.assertRaises(ValueError):e.verify_result(q,bad)
        bad=copy.deepcopy(r);bad['turnNumber']=0
        with self.assertRaises(ValueError):e.verify_result(q,bad)

    def test_selection_is_stratified_nested_and_answer_independent(self):
        rows=[{'move_number':n,'to_play':color,'game_id':f'{n}-{color}-{j}','position_id':f'{n}-{color}-{j}'}
              for n in [40,100,240] for color in ['B','W'] for j in range(50)]
        chosen,nested=e.select(rows)
        self.assertEqual(len(chosen),120);self.assertEqual(len(nested),24)
        self.assertTrue(set(nested)<={r['position_id'] for r in chosen})
        self.assertEqual(e.select(list(reversed(rows))),(chosen,nested))

    def test_invalid_response_kept_as_failure(self):
        ref={'position_id':'x','game_id':'g','legal_moves':['D4'],'target':{'best_move':'D4','top_moves':['D4']}}
        a=e.normalized({'response':'{"best_move":"D4"}'},ref,'m','source')
        self.assertTrue(a['returned']);self.assertFalse(a['schema_valid']);self.assertFalse(a['legal']);self.assertFalse(a['historical_hit5'])

    def test_engine_order_is_not_largest_winrate(self):
        _,r=self.fixture();r['moveInfos'].append({'move':'A1','order':1,'visits':1,'winrate':.99,'scoreLead':8})
        self.assertEqual(e.reference_move(r),'Q16')

    def test_complete_reporting_pipeline_with_synthetic_results(self):
        data=e.ROOT/'artifacts/rebuttal_20261112/engine/frozen'
        if not (data/'manifest.json').exists():self.skipTest('Freeze inputs before integration test')
        records=e.read_jsonl(data/'records120.jsonl');byid={r['position_id']:r for r in records}
        queries=e.read_jsonl(data/'unrestricted_queries.jsonl')
        def fake(q):
            # Deliberately synthetic engine values, scoped to a deleted temporary test directory.
            record=byid[q['id'].split('|')[1]]
            move=q['allowMoves'][0]['moves'][0] if 'allowMoves' in q else record['target']['best_move']
            return {'id':q['id'],'turnNumber':len(q['moves']),'isDuringSearch':False,
                    'rootInfo':{'visits':q['maxVisits'],'currentPlayer':record['to_play']},
                    'moveInfos':[{'move':move,'visits':q['maxVisits']-1,'order':0,'winrate':.7,'scoreLead':2.0}]}
        with tempfile.TemporaryDirectory(prefix='.synthetic-test-',dir=Path(__file__).parent) as temp:
            out=Path(temp);raw=[fake(q) for q in queries]
            e.save_lines(out/'unrestricted/raw_responses.jsonl',raw)
            e.save(out/'unrestricted/fingerprint.json',{'synthetic_test_only':True})
            forced=e.forced_queries(records,e.read_jsonl(data/'answers120.jsonl'),e.completed_results(queries,raw))
            e.save_lines(out/'forced/queries.jsonl',forced);e.save_lines(out/'forced/raw_responses.jsonl',[fake(q) for q in forced])
            e.save(out/'forced/fingerprint.json',{'synthetic_test_only':True})
            result=e.report(data,out)
            self.assertEqual(result['positions'],120)
            self.assertEqual(len(result['models']),16)
            self.assertEqual(result['models']['B0']['schema_valid']['n'],120)
            self.assertEqual(len(result['nested_ladder']),24)
            self.assertEqual(result['models']['Gemini']['score_gap_points']['mean'],0.0)

if __name__=='__main__':unittest.main()
