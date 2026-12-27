#!/usr/bin/env python3
"""Test strict Boolean scoring and prove target/private metadata do not affect prompts."""
import argparse
import copy
import json
from pathlib import Path
from common import fingerprint,utc,write_json
from rule_eval import group_scores,load_cases,make_rule_prompt,parse_legal,score_rule


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Existing test result')
    rows=load_cases(a.data)
    assert {r['legal'] for r in rows}=={False,True}
    assert parse_legal('{"legal":true}') is True
    assert parse_legal('{"legal":false}') is False
    for bad in (None,'{"legal":1}','{"legal":"true"}','{"legal":null}',
                '{"legal":false,"legal":true}','{"legal":true,"why":"x"}',
                '```json\n{"legal":true}\n```','{"legal":NaN}'):
        assert parse_legal(bad) is None
    for row in rows:
        original=make_rule_prompt(row)
        changed=copy.deepcopy(row)
        changed.update(legal=not row['legal'],rejection_reason='LEAK_SENTINEL',
            next_board_if_legal=['LEAK_SENTINEL'],event_if_legal={'LEAK_SENTINEL':True},
            case='LEAK_SENTINEL',id='LEAK_SENTINEL',source_game_id='LEAK_SENTINEL',
            parent_scenario_id='LEAK_SENTINEL',source_prefix_sha256='LEAK_SENTINEL',
            legal_moves=['LEAK_SENTINEL'],qualification='LEAK_SENTINEL')
        assert make_rule_prompt(changed)==original and 'LEAK_SENTINEL' not in original
        assert json.dumps({'board':row['previous_board']},separators=(',',':')) in original
        for move in row['history']+row['initial_stones']:
            assert move['color']+' '+move['coord'] in original
        assert score_rule(row,json.dumps({'legal':row['legal']}))['correct']==1
        assert score_rule(row,json.dumps({'legal':not row['legal']}))['correct']==0
    perfect=[{'id':r['id'],'response':json.dumps({'legal':r['legal']})} for r in rows]
    scores=group_scores(rows,perfect,100)
    assert scores['overall']['accuracy']==scores['overall']['balanced_accuracy']==1
    missing=group_scores(rows,[],0)
    assert missing['overall']['accuracy']==0 and missing['overall']['invalid']==len(rows)
    result={'status':'passed','completed_at':utc(),'engineering_only':True,'examples':len(rows),
        'checks':['strict Boolean-only parser rejects integers/strings/duplicates/extras/fences',
                  'target, outcome, case, identifier and hash perturbations leave all prompts unchanged',
                  'actual full board/setup/history actions exposed',
                  'correct/incorrect/missing scoring and source/parent aggregation'],**fingerprint()}
    write_json(a.output,result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
