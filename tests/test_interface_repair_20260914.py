import json
import pytest
from experiments.constrained_policy_20260914 import ActionTrie
from run_interface_repair_20260914 import action,move_prompt,episode,ALL_ACTIONS
from experiments.agent_environment import GoEnvironment
from go_mllm_bench.rules_v02 import board_rows
from go_mllm_bench.utils import iter_jsonl
from pathlib import Path

class CharacterTokenizer:
    def encode(self,s,add_special_tokens=False):return list(map(ord,s))
    def decode(self,ids,skip_special_tokens=False):return ''.join(map(chr,ids))

def test_trie_only_enumerated_moves_and_complete_json():
    trie=ActionTrie(CharacterTokenizer(),['A1','A10','PASS'],999)
    paths=[]
    def walk(prefix):
        for x in trie.allowed(prefix):
            if x==999:paths.append(''.join(map(chr,prefix)))
            else:walk(prefix+[x])
    walk([])
    assert {json.loads(x)['move'] for x in paths}=={'A1','A10','PASS'}
    assert len(paths)==3
    with pytest.raises(ValueError):trie.allowed(list(map(ord,'{"move":"T')))

def test_no_fallback_and_no_extra_fields():
    assert action('{"move":"PASS"}')=='PASS'
    assert action('{"move":"A1","best_move":"D4"}') is None
    assert action('PASS') is None
    assert action('{"move":"I1"}') is None
    assert action('{"move":"A20"}') is None

def test_state_access_separation():
    rows=['.'*19]*19
    visual=move_prompt('B',7.5,'PASS',[])
    oracle=move_prompt('B',7.5,'PASS',[],rows)
    assert '\n'.join(rows) not in visual
    assert '\n'.join(rows) in oracle
    assert 'legal_moves' not in visual

class CheckingPolicy:
    def __init__(self,expected,response):self.expected=expected;self.response=response
    def choose(self,text,image,moves,max_tokens):
        assert (set(moves) if moves is not None else None)==self.expected
        return dict(response=self.response,input_tokens=5,output_tokens=5)

class FakeEngine:
    def __init__(self,record):self.env=GoEnvironment.from_record(record)
    def command(self,text):
        if text.startswith('play '):self.env.play(text.split()[2])
        return ''
    def board(self):return board_rows(self.env.board)

@pytest.mark.parametrize('constraint',['raw','syntax','legal'])
def test_constraint_access_and_no_fake_win_at_cap(tmp_path,constraint):
    root=Path(__file__).resolve().parents[1]
    path=root/'artifacts/agent_pilot5_v1_20260906/records.jsonl'
    if not path.exists():
        pytest.skip('Requires downloaded dataset artifact')
    ref=next(iter_jsonl(path))
    env=GoEnvironment.from_record(ref)
    expected=None if constraint=='raw' else set(ALL_ACTIONS if constraint=='syntax' else env.legal_moves())
    move=next(m for m in env.legal_moves() if m!='PASS')
    policy=CheckingPolicy(expected,json.dumps({'move':move}))
    plan=dict(max_accepted_plies=1,max_seconds=600,max_model_calls=128,max_output_tokens_total=8192)
    result=episode(ref,ref['to_play'],'oracle',constraint,policy,FakeEngine(ref),tmp_path/'episode',plan)
    assert result['termination']=='turn_cap' and result['accepted_plies']==1
    assert not result['completed'] and result['agent_win'] is None and result['black_area_lead'] is None
    assert result['legal_mask_calls']==int(constraint=='legal')
