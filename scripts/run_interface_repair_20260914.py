#!/usr/bin/env python3
"""Frozen paired renderer test and raw/syntax/legal closed-loop intervention."""
import argparse
import json
import time
from pathlib import Path
from go_mllm_bench import protocol_v02 as protocol
from go_mllm_bench.metrics import normalize_move
from go_mllm_bench.rules_v02 import board_rows, COLUMNS
from go_mllm_bench.utils import iter_jsonl, sha256_file
from experiments.agent_environment import GoEnvironment
from experiments.board_variants import render_board, audit_render
from experiments.constrained_policy_20260914 import ConstrainedPolicy
from experiments.katago_gtp import KataGo

ALL_ACTIONS = [c+str(r) for c in COLUMNS for r in range(1,20)] + ['PASS']

def save(p, data):
    p.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')

def append(p, data):
    with p.open('a') as f:
        f.write(json.dumps(data, allow_nan=False)+'\n'); f.flush()

def action(response):
    try: obj=json.loads(response)
    except (ValueError, TypeError): return None
    return normalize_move(obj['move']) if isinstance(obj,dict) and set(obj)=={'move'} else None

def move_prompt(side, komi, last, history, grid=None):
    text=(f'Play one move in 19x19 Go. You are {side}. Komi: {komi}. '
          'Rules: Tromp-Taylor, positional superko, area scoring, multi-stone suicide permitted. '
          'GTP columns ABCDEFGHJKLMNOPQRST left to right; rows 1 to 19 bottom to top. '
          f'Last move: {last}. Accepted actions since this episode started: '+json.dumps(history)+'. '
          'Initial earlier move history is not shown.\n')
    if grid is not None:
        text+='Current board, top to bottom, B=Black W=White .=empty:\n'+'\n'.join(grid)+'\n'
    return text+'Return strict JSON with the sole key move. Its value is your chosen legal GTP coordinate or PASS. No commentary or example answers.'

def paired_images(release, out, policy, model_key, plan):
    rows=[]
    for ref in iter_jsonl(release/'interface_records.jsonl'):
        text,_=protocol.prompt(ref,'board','image',release)
        for style in ['source','dynamic']:
            image=release/'interface_media'/style/(ref['position_id']+'.png')
            x=policy.generate(text,image,max_tokens=1024)
            x.update(position_id=ref['position_id'],game_id=ref['game_id'],style=style,
                task='board',modality='image',prompt=text,max_tokens=1024)
            append(out/'interface_predictions.jsonl',x);rows.append(x)
        save(out/'progress.json',dict(stage='interface',model=model_key,requests=len(rows),target=240))
        print(json.dumps({'stage':'interface','model':model_key,'requests':len(rows)}),flush=True)
    assert len(rows)==240
    (out/'.interface_succeeded').write_text('240 paired-interface requests\n')

def episode(ref, color, state_mode, constraint, policy, engine, out, plan):
    out.mkdir(parents=True);(out/'media').mkdir()
    sgf=out/'start.sgf';sgf.write_text(ref['clean_sgf'])
    engine.command('loadsgf '+str(sgf.resolve())); assert engine.board()==ref['board']
    env=GoEnvironment.from_record(ref,max_turns=plan['max_accepted_plies'],max_seconds=plan['max_seconds'])
    begin=time.monotonic();history=[];last=ref['last_move'];calls=inp=tokens=proposals=bad=0;mask_calls=0
    while not env.check_time():
        side=env.to_play;legal=env.legal_moves()
        if side==color:
            if calls>=plan['max_model_calls'] or tokens+64>plan['max_output_tokens_total']:
                env.done=True;env.termination='model_budget_cap';break
            image=None;grid=None
            if state_mode=='oracle':grid=board_rows(env.board)
            else:
                image=out/'media'/f'{env.turns:03d}.png'
                render_board(board_rows(env.board),image,last_move=last);audit_render(board_rows(env.board),image)
            text=move_prompt(side,env.komi,last,history,grid)
            allowed=None if constraint=='raw' else (ALL_ACTIONS if constraint=='syntax' else legal)
            mask_calls+=constraint=='legal'
            x=policy.choose(text,image,allowed,max_tokens=64);calls+=1
            inp+=x['input_tokens'];tokens+=x['output_tokens']
            append(out/'predictions.jsonl',dict(x,call=calls,turn=env.turns,prompt=text,max_tokens=64))
            if env.check_time():break
            move=action(x['response']);proposals+=1;bad+=move not in legal
            if move not in legal:
                env.done=True;env.termination='invalid_final_action';break
        else:
            engine.command('kata-set-param maxVisits 64');engine.command('clear_cache')
            move=engine.command('kata-search '+side).upper()
            if env.check_time():break
            assert move in legal,'Engine/local legality mismatch'
        engine.command('play '+side+' '+move)
        if env.check_time():engine.command('undo');break
        env.play(move);grid=board_rows(env.board);assert engine.board()==grid
        history.append([side,move]);last=move
        append(out/'transitions.jsonl',dict(env.events[-1],board=grid))
        save(out/'progress.json',dict(plies=env.turns,calls=calls,seconds=time.monotonic()-begin))
    completed=env.termination=='two_passes';area=env.black_area_lead() if completed else None
    result=dict(position_id=ref['position_id'],game_id=ref['game_id'],agent_color=color,state=state_mode,
        constraint=constraint,termination=env.termination,completed=completed,accepted_plies=env.turns,
        model_calls=calls,input_tokens=inp,output_tokens=tokens,legal_mask_calls=mask_calls,
        proposals=proposals,invalid_proposals=bad,seconds=time.monotonic()-begin,
        black_area_lead=area,agent_win=None if not completed else (area>0 if color=='B' else area<0),
        agent_passes=sum(m=='PASS' and s==color for s,m in history),
        engine_passes=sum(m=='PASS' and s!=color for s,m in history),
        initial_sgf_sha256=sha256_file(sgf))
    if completed:result['engine_final_score']=engine.command('final_score')
    save(out/'result.json',result)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--release',type=Path,required=True)
    p.add_argument('--model-key',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--stage',choices=['interface','play','smoke'],required=True);a=p.parse_args()
    plan=json.loads((a.release/'manifest.json').read_text())
    for name,h in plan['files_sha256'].items():assert sha256_file(a.release/name)==h,name
    assert sha256_file(plan['engine']['network'])==plan['engine']['network_sha256']
    assert sha256_file(Path(plan['engine']['binary']).parent/'usr/bin/katago')==plan['engine']['binary_sha256']
    a.output.mkdir(parents=True,exist_ok=False)
    model=plan['models'][a.model_key];policy=ConstrainedPolicy(plan['base_model'],model['adapter'],model['adapter_sha256'])
    meta=dict(status='running',stage=a.stage,model_key=a.model_key,policy=policy.meta,
        manifest_sha256=sha256_file(a.release/'manifest.json'),runner_sha256=sha256_file(__file__))
    save(a.output/'run.json',meta)
    if a.stage=='interface':paired_images(a.release,a.output,policy,a.model_key,plan)
    elif a.stage=='smoke':
        ref=next(iter_jsonl(a.release/'play_records.jsonl'))
        for moves in [['PASS'],['A1','T19','PASS'],ALL_ACTIONS]:
            x=policy.choose(move_prompt(ref['to_play'],ref['komi'],ref['last_move'],[],ref['board']),None,moves)
            assert action(x['response']) in moves;append(a.output/'smoke.jsonl',x)
    else:
        results=[]
        with KataGo(plan['engine']['binary'],plan['engine']['network'],a.release/'configs/agent_katago_v1.cfg',a.output/'engine') as engine:
            for ref in iter_jsonl(a.release/'play_records.jsonl'):
                for color in ['B','W']:
                    for state in ['vision','oracle']:
                        for constraint in ['raw','syntax','legal']:
                            name=ref['position_id']+'_'+color+'_'+state+'_'+constraint
                            x=episode(ref,color,state,constraint,policy,engine,a.output/'episodes'/name,plan)
                            results.append(x);append(a.output/'episodes.jsonl',x)
                            save(a.output/'progress.json',dict(stage='play',episodes=len(results),target=60,latest=x))
                            print(json.dumps(dict(stage='play',model=a.model_key,episodes=len(results),termination=x['termination'],plies=x['accepted_plies'])),flush=True)
        assert len(results)==60
    meta['status']='complete';save(a.output/'run.json',meta);(a.output/'.succeeded').write_text('complete\n')

if __name__=='__main__':main()
