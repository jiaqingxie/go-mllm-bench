#!/usr/bin/env python3
"""Bounded actual interaction; never describe incomplete episodes as game wins."""
import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from go_mllm_bench import protocol_v02 as protocol
from go_mllm_bench.metrics import normalize_move
from go_mllm_bench.rules_v02 import board_rows
from go_mllm_bench.utils import iter_jsonl,sha256_file
from experiments.agent_environment import GoEnvironment
from experiments.board_variants import render_board,audit_render
from experiments.native_policy import NativePolicy
from experiments.katago_gtp import KataGo


def action(response):
    obj=protocol.parse(response)
    if obj is None or set(obj)!={'move'}: return None
    return normalize_move(obj['move'])


def policy_prompt(env,last,history,mode,advice=None):
    text=f'Play one move in19x19 Go. You are {env.to_play}. Komi:{env.komi}. Rules:Tromp-Taylor, positional superko, area scoring, multi-stone suicide permitted. GTP columns ABCDEFGHJKLMNOPQRST left to right; rows1 to19 bottom to top. Last move:{last}. '
    text+='Accepted actions since this episode started:'+json.dumps(history)+'. Initial earlier move history is not shown.\n'
    if mode=='oracle_state': text+='Current board, top to bottom, B=Black W=White .=empty:\n'+'\n'.join(board_rows(env.board))+'\n'
    if advice: text+='Bounded engine tool recommends '+advice+'. You may follow or choose another move.\n'
    return text+'Return strict JSON with only the key move and a legal GTP coordinate or PASS as its string value. No explanations or example answers.'


def run_episode(record,color,mode,policy,engine,out,plan):
    out.mkdir(parents=True); (out/'media').mkdir(); sgf=out/'start.sgf'; sgf.write_text(record['clean_sgf'])
    engine.command('loadsgf '+str(sgf.resolve())); assert engine.board()==record['board']
    env=GoEnvironment.from_record(record,max_turns=plan['max_accepted_plies_per_episode'],max_seconds=plan['max_seconds_per_episode'])
    calls=tool_calls=illegal_attempts=output_tokens=input_tokens=0; history=[]; last=record['last_move']; start=time.monotonic()
    def generate(text,image):
        nonlocal calls,output_tokens,input_tokens
        if calls>=plan['max_model_calls_per_episode']: return None
        calls+=1
        try: result=policy.generate(text,image,max_tokens=plan['max_output_tokens_per_call'])
        except Exception as exc:
            with (out/'predictions.jsonl').open('a') as f: f.write(json.dumps({'call':calls,'error':type(exc).__name__+': '+str(exc)})+'\n')
            raise
        output_tokens+=result['output_tokens']; input_tokens+=result['input_tokens']
        with (out/'predictions.jsonl').open('a') as f: f.write(json.dumps(dict(result,call=calls,turn=env.turns,mode=mode))+'\n'); f.flush()
        return result['response']
    while not env.check_time():
        side=env.to_play
        if side==color:
            if calls>=plan['max_model_calls_per_episode']:
                env.done=True; env.termination='model_call_cap'; break
            image=None; advice=None
            if mode!='oracle_state':
                image=out/'media'/f'{env.turns:03d}.png'; render_board(board_rows(env.board),image,last_move=last); audit_render(board_rows(env.board),image)
            if mode=='vision_engine':
                engine.command('kata-set-param maxVisits 16'); engine.command('clear_cache')
                advice=engine.command('kata-search '+side).upper(); tool_calls+=1
                assert advice in env.legal_moves() and engine.board()==board_rows(env.board)
            text=policy_prompt(env,last,history,mode,advice); response=generate(text,image); move=action(response)
            legal=move in env.legal_moves(); illegal_attempts+=not legal
            if mode=='vision_legality':
                tool_calls+=1
                with (out/'tools.jsonl').open('a') as f: f.write(json.dumps({'turn':env.turns,'proposal':response,'legal':legal})+'\n')
                if not legal and calls<plan['max_model_calls_per_episode'] and not env.check_time():
                    response=generate(text+'\nLegality tool feedback: your previous response '+json.dumps(response)+' was malformed or illegal. You have one correction; give a legal move.',image)
                    move=action(response); legal=move in env.legal_moves(); illegal_attempts+=not legal
            if env.check_time(): break
            if not legal:
                env.done=True; env.termination='invalid_final_action'; break
        else:
            engine.command('kata-set-param maxVisits 64'); engine.command('clear_cache')
            move=engine.command('kata-search '+side).upper()
            if env.check_time(): break
            if move not in env.legal_moves(): raise ValueError('Engine/local legality mismatch')
        engine.command('play '+side+' '+move)
        if env.check_time():
            engine.command('undo'); break
        env.play(move)
        assert engine.board()==board_rows(env.board),'engine/environment state drift'
        history.append([side,move]); last=move
        with (out/'transitions.jsonl').open('a') as f: f.write(json.dumps(dict(env.events[-1],board=board_rows(env.board)))+'\n'); f.flush()
        (out/'progress.json').write_text(json.dumps({'plies':env.turns,'calls':calls,'mode':mode,'seconds':time.monotonic()-start})+'\n')
    completed=env.termination=='two_passes'; area=env.black_area_lead() if completed else None
    result={'position_id':record['position_id'],'game_id':record['game_id'],'agent_color':color,'mode':mode,
        'termination':env.termination,'completed':completed,'accepted_plies':env.turns,'model_calls':calls,'tool_calls':tool_calls,
        'illegal_attempts':illegal_attempts,'input_tokens':input_tokens,'output_tokens':output_tokens,
        'seconds':time.monotonic()-start,'black_area_lead':area,
        'agent_win':None if not completed else ((area>0) if color=='B' else (area<0)),
        'draw':None if not completed else area==0,'initial_sgf_sha256':sha256_file(sgf)}
    if completed: result['engine_final_score']=engine.command('final_score')
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n'); return result


def main():
    p=argparse.ArgumentParser()
    for key in ('release','model','binary','network','engine-config','output'): p.add_argument('--'+key,required=True)
    p.add_argument('--dry-run',action='store_true'); args=p.parse_args(); release=Path(args.release); out=Path(args.output)
    plan=json.loads((release/'manifest.json').read_text()); audit=plan['engine_acceptance']
    assert audit['model_sha256']==sha256_file(args.network) and audit['config_sha256']==sha256_file(args.engine_config)
    assert audit['engine_binary_sha256']==sha256_file(Path(args.binary).parent/'usr/bin/katago')
    assert sha256_file(release/'records.jsonl')==plan['records_sha256']; records=list(iter_jsonl(release/'records.jsonl'))
    assert len(records)==5 and plan['episodes']==40 and plan['max_total_model_calls']==2560
    if args.dry_run: print(json.dumps({'episodes':40,'calls_upper_bound':2560,'no_inference':True})); return
    if out.exists(): raise ValueError('Existing game output; no implicit resume')
    policy=NativePolicy(args.model); out.mkdir(parents=True)
    meta=dict(policy.meta,manifest_sha256=sha256_file(release/'manifest.json'),runner_sha256=sha256_file(__file__),
        environment_sha256=sha256_file(Path(__file__).resolve().parents[1]/'experiments/agent_environment.py'),status='running',plan=plan)
    (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n'); results=[]
    with KataGo(args.binary,args.network,args.engine_config,out/'engine') as engine:
        for record in records:
            for color in plan['agent_colors']:
                for mode in plan['modes']:
                    name=record['position_id']+'_'+color+'_'+mode
                    result=run_episode(record,color,mode,policy,engine,out/'episodes'/name,plan); results.append(result)
                    with (out/'episodes.jsonl').open('a') as f: f.write(json.dumps(result)+'\n'); f.flush()
                    print(json.dumps({'completed_episodes':len(results),'target':40,'termination':result['termination'],'calls':result['model_calls']}),flush=True)
                    (out/'progress.json').write_text(json.dumps({'episodes':len(results),'target':40,'model_calls':sum(r['model_calls'] for r in results)})+'\n')
    summary={'episodes':len(results),'starting_games':5,'modes':{},'qualification':plan['unit']+'; '+plan['score']}
    for mode in plan['modes']:
        subset=[r for r in results if r['mode']==mode]
        summary['modes'][mode]={'episodes':len(subset),'completed':sum(r['completed'] for r in subset),
            'completed_wins':sum(r['agent_win'] is True for r in subset),'termination_counts':dict(Counter(r['termination'] for r in subset)),
            'model_calls':sum(r['model_calls'] for r in subset),'tool_calls':sum(r['tool_calls'] for r in subset),
            'illegal_attempts':sum(r['illegal_attempts'] for r in subset),'output_tokens':sum(r['output_tokens'] for r in subset)}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); meta['status']='complete'; (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n'); (out/'.succeeded').write_text('complete\n')


if __name__=='__main__': main()
