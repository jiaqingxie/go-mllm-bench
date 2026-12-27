import pytest
from experiments.agent_environment import GoEnvironment,InvalidAction,ToolBudget
from go_mllm_bench.rules_v02 import key,board_rows
from go_mllm_bench.utils import iter_jsonl


def test_occupied_move_is_not_repaired_or_applied():
    env=GoEnvironment(); env.play('D4'); before=(key(env.board),env.to_play,env.turns)
    with pytest.raises(InvalidAction):
        env.play('D4')
    assert (key(env.board),env.to_play,env.turns)==before
    assert env.events[-1]['accepted'] is False


def test_two_passes_score_and_prevent_further_play():
    env=GoEnvironment(); env.play('PASS'); env.play('PASS')
    assert env.done and env.termination=='two_passes' and env.black_area_lead()==-7.5
    with pytest.raises(InvalidAction):
        env.play('D4')


def test_caps_are_not_wins():
    env=GoEnvironment(max_turns=1); env.play('D4')
    assert env.termination=='turn_cap'
    with pytest.raises(ValueError):
        env.black_area_lead()
    t=[0.]; env=GoEnvironment(max_seconds=1,clock=lambda:t[0]); t[0]=2.
    with pytest.raises(InvalidAction):
        env.play('D4')
    assert env.termination=='wall_time_cap' and env.turns==0


def test_tool_budget_is_checked_before_call_and_vision_does_not_leak_board():
    env=GoEnvironment(); budget=ToolBudget(1)
    assert env.query_legality('D4',budget)=={'legal':True}
    with pytest.raises(InvalidAction):
        env.query_legality('Q16',budget)
    assert budget.used==1
    assert 'board' not in env.observation('vision',render=lambda _: 'validated-render-placeholder')
    assert 'board' in env.observation('oracle_state')
    with pytest.raises(ValueError):
        env.observation('vision')


def test_strict_action_json():
    env=GoEnvironment()
    for bad in ('D4','```json\n{"move":"D4"}\n```','{"move":"D4","move":"Q16"}','{"move":"I1"}'):
        with pytest.raises(InvalidAction):
            env.play_json(bad)
    assert env.turns==0
    env.play_json('{"move":"d4"}'); assert env.turns==1


def test_capture_and_positional_repetition():
    env=GoEnvironment()
    env.board.play(0,0,'w'); env.board.play(1,0,'b')
    env.history={key(env.board)}; env.play('B1')
    assert env.board.get(0,0) is None
    env=GoEnvironment(); future=env.board.copy(); future.play(3,3,'b')
    env.history.add(key(future))
    assert 'D4' not in env.legal_moves()


def test_multistone_self_capture_is_allowed_if_state_is_new():
    env=GoEnvironment(); env.board.play(0,0,'b')
    for p in ((1,0),(1,1),(0,2)):
        env.board.play(*p,'w')
    env.history={key(env.board)}
    assert 'B1' in env.legal_moves()
    env.play('B1'); assert env.board.get(0,0) is None and env.board.get(0,1) is None


def test_replay_and_legality_match_all_disjoint_development_records():
    from pathlib import Path
    import pytest
    path = Path('artifacts/diagnostic_dev12_20260906/records.jsonl')
    if not path.exists():
        pytest.skip('Requires downloaded dataset artifact')
    for record in iter_jsonl(path):
        env=GoEnvironment.from_record(record)
        assert board_rows(env.board)==record['board']
        assert set(env.legal_moves())==set(record['legal_moves'])


def test_pass_count_is_preserved_when_starting_from_history():
    env=GoEnvironment.from_record({'komi':7.5,'clean_sgf':'(;SZ[19]KM[7.5];B[])',
        'board':['.'*19]*19,'to_play':'W'})
    assert env.passes==1
    env.play('PASS'); assert env.termination=='two_passes'
