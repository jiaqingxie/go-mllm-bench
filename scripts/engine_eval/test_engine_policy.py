"""Engineering fixtures only. No actual KataGo/model/API execution occurs."""
import copy
import io
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np

from common import digest, load, save, sha, lines
from setup import parse_board, validate_setup, placement_witness, coord, index
from prepare import smoke_refs
from study import ARMS, create_cohort, policy_query, reference_query, select_actions, quality_rows, true_state, eligible_cache, cached_for
from transport import Ledger, UnknownOutcome, run_queries, verify_result, expected_player
from analyze import bootstrap_indices, summarize


def response(q,move='PASS',score=1.0):
    return {'id':q['id'],'isDuringSearch':False,'turnNumber':len(q['moves']),
        'rootInfo':{'visits':q['maxVisits'],'currentPlayer':expected_player(q),'scoreLead':score,'winrate':.55},
        'moveInfos':[{'move':'pass' if move=='PASS' else move,'order':0,'visits':q['maxVisits']-1,
                      'scoreLead':score,'winrate':.55}]}


def fixture():
    refs=smoke_refs()
    src=[{'position_id':r['position_id'],'game_id':r['game_id'],'state':a,
        'request_id':r['position_id']+a,'upstream_raw_response':None if a=='oracle' else __import__('json').dumps({'board':r['board']}),
        'upstream_valid':True,'upstream_exact':True} for r in refs for a in ARMS]
    return refs,*create_cohort(src,refs)


class Tests(unittest.TestCase):
    def test_strict_board_and_no_repair(self):
        empty=['.'*19]*19
        self.assertEqual(parse_board(__import__('json').dumps({'board':empty})),empty)
        self.assertIsNone(parse_board('{"board":[],"board":[]}'))
        self.assertIsNone(parse_board(__import__('json').dumps({'board':empty,'extra':True})))
        b=[list(r) for r in empty];b[0][0]='B';b[0][1]='W';b[1][0]='W'
        board=[''.join(r) for r in b];before=copy.deepcopy(board)
        self.assertEqual(validate_setup(board)['status'],'zero_liberty_chain')
        self.assertEqual(board,before)
        with self.assertRaises(ValueError):placement_witness(board)

    def test_placement_exact_and_coordinate_bijection(self):
        board=smoke_refs()[1]['board'];w=placement_witness(board)
        self.assertEqual(w['exact_cells'],361)
        self.assertEqual(w['placements'],3)
        self.assertEqual(w['roundtrip_sha256'],digest(board))
        self.assertEqual([index(coord(i)) for i in range(361)],list(range(361)))

    def test_occupancy_no_history_leak_and_side_identity(self):
        refs,cohort,queries=fixture()
        self.assertEqual(len(cohort),6);self.assertEqual(len(queries),2)
        for q in queries:
            self.assertEqual(q['moves'],[])
            self.assertNotIn('legal_moves',q);self.assertNotIn('allowMoves',q)
        q=policy_query(refs[0]['board'],refs[0]);r={**refs[0],'to_play':'W'}
        self.assertNotEqual(q['id'],policy_query(r['board'],r)['id'])
        self.assertEqual(q['initialPlayer'],'B')
        self.assertTrue(reference_query(refs[0])['moves'])

    def test_authentic_history_and_legal_metadata(self):
        ref=smoke_refs()[0];self.assertEqual(true_state(ref).to_play,'B')
        bad=copy.deepcopy(ref);bad['legal_moves']=[]
        with self.assertRaises(ValueError):true_state(bad)
        bad=copy.deepcopy(ref);bad['to_play']='W'
        with self.assertRaises(ValueError):true_state(bad)

    def test_white_root_budget_and_singleton_visits(self):
        ref=smoke_refs()[1];q=policy_query(ref['board'],ref);r=response(q)
        self.assertEqual(r['rootInfo']['currentPlayer'],'W');verify_result(q,r)
        wrong=copy.deepcopy(r);wrong['rootInfo']['currentPlayer']='B'
        with self.assertRaises(ValueError):verify_result(q,wrong)
        wrong=copy.deepcopy(r);wrong['rootInfo']['visits']=4095
        with self.assertRaises(ValueError):verify_result(q,wrong)
        fq=reference_query(ref,'PASS');verify_result(fq,response(fq))
        wrong=response(fq,'D4')
        with self.assertRaises(ValueError):verify_result(fq,wrong)
        wrong=response(q);wrong['moveInfos'].append(dict(wrong['moveInfos'][0]))
        with self.assertRaises(ValueError):verify_result(q,wrong)

    def test_ledger_known_reuse_unknown_no_retry(self):
        q=policy_query(smoke_refs()[0]['board'],smoke_refs()[0])
        with tempfile.TemporaryDirectory() as t:
            l=Ledger(t,[q],'runtime');l.dispatch(q)
            with self.assertRaises(UnknownOutcome):Ledger(t,[q],'runtime')
            l.receipt(__import__('json').dumps(response(q)))
            again=Ledger(t,[q],'runtime');self.assertEqual(len(again.finals),1)
            with self.assertRaises(ValueError):again.dispatch(q)
            with self.assertRaises(ValueError):Ledger(t,[q],'changed-runtime')
            with self.assertRaises(ValueError):again.receipt(__import__('json').dumps(response(q)))

    def test_raw_malformed_preserved_and_unresolved(self):
        q=policy_query(smoke_refs()[0]['board'],smoke_refs()[0])
        with tempfile.TemporaryDirectory() as t:
            l=Ledger(t,[q],'runtime');l.dispatch(q)
            with self.assertRaises(ValueError):l.receipt('not json')
            self.assertIn('not json',(Path(t)/'wire_stream.jsonl').read_text())
            with self.assertRaises(UnknownOutcome):Ledger(t,[q],'runtime')

    def test_mock_transport_out_of_order_and_no_redispatch(self):
        refs,cohort,qs=fixture()
        calls=[]
        class Process:
            def __init__(self,*args,**kwargs):
                calls.append(args);self.stdin=io.StringIO()
                self.stdout=io.StringIO(''.join(__import__('json').dumps(response(q))+'\n' for q in reversed(qs)))
                self.returncode=0
            def wait(self,timeout=None):return 0
            def poll(self):return 0
        with tempfile.TemporaryDirectory() as t:
            t=Path(t);dummy=t/'dummy';dummy.write_text('no executable; fixture only')
            runtime={'concurrency':8}
            for field in ('binary','launcher','network','config'):
                runtime[field]=str(dummy);runtime[field+'_sha256']=sha(dummy)
            out=t/'out'
            got=run_queries(qs,out,runtime,'fixture',factory=Process)
            self.assertEqual(set(got),{q['id'] for q in qs})
            self.assertEqual(len(calls),1)
            again=run_queries(qs,out,runtime,'fixture',factory=Process)
            self.assertEqual(got,again);self.assertEqual(len(calls),1)
            (out/'complete.json').unlink()
            with self.assertRaises(UnknownOutcome):run_queries(qs,out,runtime,'fixture',factory=Process)
            self.assertEqual(len(calls),1)
            (out/'stderr_fixture.log').write_text('WARNING: fixture unreviewed warning')
            with self.assertRaises(ValueError):run_queries(qs,out,runtime,'fixture',factory=Process)
            self.assertEqual(len(calls),1)

    def test_engine_error_preserved_and_pending_not_resent(self):
        refs,cohort,qs=fixture()
        with tempfile.TemporaryDirectory() as t:
            ledger=Ledger(t,qs,'fixture')
            for q in qs:ledger.dispatch(q)
            with self.assertRaises(ValueError):
                ledger.receipt(__import__('json').dumps({'id':qs[0]['id'],'error':'fixture deliberate engine error'}))
            self.assertTrue((Path(t)/'raw_responses.jsonl').exists())
            with self.assertRaises(ValueError):Ledger(t,qs,'fixture')
            # Offline diagnostics retain known policy failure, unresolved other
            # policy, and missing evaluator as distinct categories.
            items,_=select_actions(cohort,refs,{}, {},{qs[0]['id']:'fixture error'})
            rows=quality_rows(items,{})
            self.assertEqual(sum(r['acceptable'] is False for r in rows),3)
            self.assertEqual(sum(r['acceptable'] is None for r in rows),3)

    def assert_failure_retains_later_stdout(self, malformed):
        qs=fixture()[2];calls=[]
        first='not JSON\n' if malformed else __import__('json').dumps({'id':qs[0]['id'],'error':'fixture engine error'})+'\n'
        second=__import__('json').dumps(response(qs[1]))+'\n'
        class Process:
            def __init__(self,*args,**kwargs):
                calls.append(args);self.stdin=io.StringIO();self.stdout=io.StringIO(first+second);self.returncode=0
            def wait(self,timeout=None):return 0
            def poll(self):return 0
        with tempfile.TemporaryDirectory() as t:
            t=Path(t);dummy=t/'dummy';dummy.write_text('not executable; mock only')
            rt={'concurrency':8}
            for field in ('binary','launcher','network','config'):
                rt[field]=str(dummy);rt[field+'_sha256']=sha(dummy)
            out=t/'ledger'
            with self.assertRaises(ValueError):run_queries(qs,out,rt,'fixture',factory=Process)
            wire=lines(out/'wire_stream.jsonl')
            self.assertEqual([r['raw'] for r in wire],[first,second])
            self.assertEqual(len(lines(out/'dispatch.jsonl')),2)
            self.assertEqual(len(lines(out/'raw_responses.jsonl')),0 if malformed else 1)
            self.assertFalse((out/'complete.json').exists())
            ingestion=lines(out/'ingestion_sessions.jsonl')[-1]
            self.assertEqual(ingestion['persisted_lines'],2)
            self.assertTrue(ingestion['stdout_eof']);self.assertFalse(ingestion['reader_alive'])
            with self.assertRaises((ValueError,UnknownOutcome)):
                run_queries(qs,out,rt,'fixture',factory=Process)
            self.assertEqual(len(calls),1)  # Later durable reply is NOT automatically accepted/retried.

    def test_error_followed_by_valid_final_is_durable_before_queue(self):
        self.assert_failure_retains_later_stdout(False)

    def test_malformed_followed_by_valid_final_is_durable_before_queue(self):
        self.assert_failure_retains_later_stdout(True)

    def test_cache_exact_query_and_all_runtime_bindings(self):
        ref=smoke_refs()[0]
        runtime={k+'_sha256':k+'-fixture-hash' for k in ('binary','launcher','network','config')}
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);bindings={}
            for stage,forced in [('unrestricted',None),('forced','PASS')]:
                folder=root/'artifacts/rebuttal_20261112/engine/gpu_production'/stage;folder.mkdir(parents=True)
                q=reference_query(ref,forced)
                (folder/'queries.jsonl').write_text(__import__('json').dumps(q)+'\n')
                (folder/'raw_responses.jsonl').write_text(__import__('json').dumps(response(q))+'\n')
                save(folder/'fingerprint.json',runtime)
                save(folder/'complete.json',{'status':'complete','queries':1,
                    'queries_sha256':sha(folder/'queries.jsonl'),'raw_responses_sha256':sha(folder/'raw_responses.jsonl'),
                    'fingerprint_sha256':sha(folder/'fingerprint.json')})
                bindings.update({str(p.relative_to(root)):sha(p) for p in folder.iterdir()})
            protocol={'cache_policy':{'allowed_source_files_sha256':bindings}}
            with patch('study.project_root',return_value=root):
                cache=eligible_cache(protocol,runtime);self.assertEqual(len(cache),2)
                q=reference_query(ref)
                self.assertEqual(len(cached_for([q],cache)[0]),1)
                changed={**q,'komi':6.5}
                self.assertEqual(len(cached_for([changed],cache)[0]),0)
                for field in ('binary','launcher','network','config'):
                    bad={**runtime,field+'_sha256':'wrong'}
                    with self.assertRaises(ValueError):eligible_cache(protocol,bad)

    def test_mock_end_to_end_shared_forced_response(self):
        refs,cohort,qs=fixture();pol={q['id']:response(q) for q in qs}
        rqs=[reference_query(r) for r in refs];reference={q['id']:response(q) for q in rqs}
        items,forced=select_actions(cohort,refs,pol,reference)
        self.assertEqual(len(forced),2)
        self.assertTrue(all(i['forced_selected_id']==i['forced_reference_id'] for i in items))
        rows=quality_rows(items,{q['id']:response(q) for q in forced})
        self.assertTrue(all(r['acceptable'] and r['score_gap']==0 for r in rows))
        draws=bootstrap_indices(refs,200)
        report=summarize(rows,refs,draws)
        self.assertTrue(report['complete_primary'])
        self.assertTrue(all(c['estimate']==0 for c in report['contrasts']))

    def test_missing_evaluator_is_missing_not_policy_failure(self):
        refs,cohort,qs=fixture();pol={q['id']:response(q) for q in qs}
        rqs=[reference_query(r) for r in refs];reference={q['id']:response(q) for q in rqs}
        items,forced=select_actions(cohort,refs,pol,reference)
        rows=quality_rows(items,{})
        report=summarize(rows,refs,bootstrap_indices(refs,200))
        self.assertFalse(report['complete_primary'])
        self.assertIsNone(report['arms']['B2']['acceptable_rate'])
        self.assertEqual(report['arms']['B2']['acceptable_bounds'],[0,1])
        self.assertEqual(report['arms']['B2']['metrics']['score_gap']['undefined_draws'],200)

    def test_invalid_setup_retains_denominator(self):
        refs,cohort,qs=fixture();cohort[1].update(setup_admissible=False,status='upstream_schema_invalid')
        pol={q['id']:response(q) for q in qs};rqs=[reference_query(r) for r in refs]
        items,forced=select_actions(cohort,refs,pol,{q['id']:response(q) for q in rqs})
        rows=quality_rows(items,{q['id']:response(q) for q in forced})
        report=summarize(rows,refs,bootstrap_indices(refs,200))
        self.assertEqual(report['arms']['B2']['denominator'],2)
        self.assertEqual(report['arms']['B2']['acceptable_rate'],.5)

    def test_mover_sign_negative_gap_preserved(self):
        item={'setup_admissible':True,'policy_status':'completed','true_legal':True,'to_play':'W',
              'forced_reference_id':'r','forced_selected_id':'s'}
        vals={'r':{'moveInfos':[{'visits':4095,'scoreLead':3.,'winrate':.7}]},
              's':{'moveInfos':[{'visits':4095,'scoreLead':1.,'winrate':.5}]}}
        row=quality_rows([item],vals)[0]
        self.assertEqual(row['score_gap'],-2.);self.assertAlmostEqual(row['win_gap_pp'],-20.)
        self.assertTrue(row['acceptable'])


if __name__=='__main__':unittest.main()
