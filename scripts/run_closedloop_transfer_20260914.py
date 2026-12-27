#!/usr/bin/env python3
"""Frozen base/adapted closed-loop comparison and visual-initialized rule ledger."""
import argparse,json,time,hashlib
from pathlib import Path
from collections import Counter
from go_mllm_bench import protocol_v02 as protocol
from go_mllm_bench.metrics import normalize_move
from go_mllm_bench.rules_v02 import board_rows
from go_mllm_bench.utils import sha256_file,iter_jsonl
import report_scoring_v02 as scoring
from experiments.agent_environment import GoEnvironment
from experiments.state_ledger_20260914 import StateLedger
from experiments.adapted_policy_20260914 import AdaptedPolicy
from experiments.board_variants import render_board,audit_render
from experiments.katago_gtp import KataGo

def save(p,d): p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def append(p,d):
 with p.open('a') as f: f.write(json.dumps(d,allow_nan=False)+'\n'); f.flush()
def action(response):
 obj=protocol.parse(response)
 return normalize_move(obj['best_move']) if scoring.valid_schema(obj,'katago') else None

def prompt(side,komi,last,history,grid=None):
 text=(f'Play one move in 19x19 Go. You are {side}. Komi: {komi}. Rules: Tromp-Taylor, positional superko, area scoring, multi-stone suicide permitted. '
       f'GTP columns ABCDEFGHJKLMNOPQRST left to right; rows 1 to 19 bottom to top. Last move: {last}. '
       'Accepted actions since this episode started: '+json.dumps(history)+'. Initial earlier move history is not shown.\n')
 if grid is not None: text+='Current board, top to bottom, B=Black W=White .=empty:\n'+'\n'.join(grid)+'\n'
 return text+('Return strict JSON with exactly best_move, top_moves, black_winrate, black_score_lead. '
   'best_move is a legal GTP coordinate or PASS; top_moves is one to five distinct ranked legal coordinates starting with best_move. '
   'black_winrate is Black win probability between 0 and 1; black_score_lead is the numerical Black score lead. No commentary or example answers.')

def run_episode(record,color,mode,policy,engine,out,plan):
 out.mkdir(parents=True,exist_ok=False); (out/'media').mkdir()
 sgf=out/'start.sgf'; sgf.write_text(record['clean_sgf']); engine.command('loadsgf '+str(sgf.resolve()))
 assert engine.board()==record['board']
 env=GoEnvironment.from_record(record,max_turns=plan['max_accepted_plies'],max_seconds=plan['max_seconds'])
 start=time.monotonic(); calls=inp=tok=tools=illegal=proposals=0; history=[]; last=record['last_move']; ledger=None
 ledger_checks=ledger_exact=ledger_cells=0; initial_exact=None
 def generate(text,image,max_tokens,role):
  nonlocal calls,inp,tok
  remaining=plan['max_output_tokens_total']-tok
  if calls>=plan['max_model_calls'] or remaining<=0:
   env.done=True; env.termination='model_budget_cap'; return None
  calls+=1; budget=min(max_tokens,remaining)
  result=policy.generate(text,image,max_tokens=budget)
  assert result['output_tokens']<=budget
  inp+=result['input_tokens']; tok+=result['output_tokens']
  append(out/'predictions.jsonl',dict(result,call=calls,turn=env.turns,role=role,prompt=text,max_tokens=budget))
  if env.check_time(): return None
  return result['response']
 if mode=='ledger':
  image=out/'media/initial.png'; render_board(record['board'],image,last_move=last); audit_render(record['board'],image)
  # Same frozen T1 request contract, fresh deterministic episode observation.
  text,_=protocol.prompt(record,'board','image',out)
  response=generate(text,image,1024,'initialize_state')
  if not env.done:
   obj=protocol.parse(response)
   if not scoring.valid_schema(obj,'board'):
    env.done=True; env.termination='invalid_initial_state'
   else:
    initial_exact=obj['board']==record['board']
    try: ledger=StateLedger(obj['board'],env.to_play)
    except ValueError: env.done=True; env.termination='invalid_initial_state'
 while not env.check_time():
  side=env.to_play
  if side==color:
   grid=None; image=None
   if mode=='oracle': grid=board_rows(env.board)
   elif mode=='ledger': grid=ledger.rows()
   else:
    image=out/'media'/f'{env.turns:03d}.png'; render_board(board_rows(env.board),image,last_move=last); audit_render(board_rows(env.board),image)
   text=prompt(side,env.komi,last,history,grid)
   response=generate(text,image,512,'decision')
   if env.done: break
   move=action(response); legal=move in env.legal_moves(); proposals+=1; illegal+=not legal
   if mode=='legality':
    tools+=1; append(out/'tools.jsonl',{'turn':env.turns,'proposal':response,'legal':legal})
    if not legal:
     response=generate(text+'\nLegality feedback: your prior response '+json.dumps(response)+' was malformed or illegal. You have one correction.',image,512,'correction')
     if env.done: break
     move=action(response); legal=move in env.legal_moves(); proposals+=1; illegal+=not legal
   if not legal:
    env.done=True; env.termination='invalid_final_action'; break
  else:
   engine.command('kata-set-param maxVisits 64'); engine.command('clear_cache'); move=engine.command('kata-search '+side).upper()
   if env.check_time(): break
   if move not in env.legal_moves(): raise ValueError('Engine/local legality disagreement')
  engine.command('play '+side+' '+move)
  if env.check_time(): engine.command('undo'); break
  env.play(move); true=board_rows(env.board); assert engine.board()==true
  history.append([side,move]); last=move
  event=dict(env.events[-1],board=true)
  if ledger:
   tools+=1
   try: ledger.observe(side,move)
   except ValueError as e:
    event['ledger_error']=str(e); env.done=True; env.termination='ledger_inconsistent'
   else:
    pred=ledger.rows(); event['ledger_board']=pred; event['ledger_exact']=pred==true
    ledger_checks+=1; ledger_exact+=pred==true
    ledger_cells+=sum(a==b for ar,br in zip(pred,true) for a,b in zip(ar,br))
  append(out/'transitions.jsonl',event)
  save(out/'progress.json',{'plies':env.turns,'calls':calls,'seconds':time.monotonic()-start})
 completed=env.termination=='two_passes'; area=env.black_area_lead() if completed else None
 result={'position_id':record['position_id'],'game_id':record['game_id'],'agent_color':color,'mode':mode,
   'termination':env.termination,'completed':completed,'accepted_plies':env.turns,'model_calls':calls,
   'input_tokens':inp,'output_tokens':tok,'tool_calls':tools,'proposals':proposals,'illegal_attempts':illegal,
   'seconds':time.monotonic()-start,'black_area_lead':area,
   'agent_win':None if not completed else (area>0 if color=='B' else area<0),
   'initial_board_exact':initial_exact,'ledger_checks':ledger_checks,'ledger_exact':ledger_exact,'ledger_cell_correct':ledger_cells,
   'initial_sgf_sha256':sha256_file(sgf)}
 if completed: result['engine_final_score']=engine.command('final_score')
 save(out/'result.json',result); return result

def main():
 p=argparse.ArgumentParser(); p.add_argument('--release',type=Path,required=True); p.add_argument('--model-key',required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
 plan=json.loads((a.release/'manifest.json').read_text()); model=plan['models'][a.model_key]
 assert sha256_file(a.release/'records.jsonl')==plan['records_sha256']
 for rel,h in plan['code_sha256'].items(): assert sha256_file(a.release/rel)==h
 assert sha256_file(plan['engine']['network'])==plan['engine']['network_sha256']
 assert sha256_file(Path(plan['engine']['binary']).parent/'usr/bin/katago')==plan['engine']['binary_sha256']
 assert sha256_file(a.release/'configs/agent_katago_v1.cfg')==plan['engine']['config_sha256']
 if a.output.exists(): raise ValueError('No implicit overwrite or partial-episode retry')
 policy=AdaptedPolicy(plan['base_model'],model['adapter'],model['adapter_sha256']); a.output.mkdir(parents=True)
 meta={'status':'running','model_key':a.model_key,'manifest_sha256':sha256_file(a.release/'manifest.json'),'policy':policy.meta,'runner_sha256':sha256_file(__file__)}
 save(a.output/'run.json',meta); results=[]
 with KataGo(plan['engine']['binary'],plan['engine']['network'],a.release/'configs/agent_katago_v1.cfg',a.output/'engine') as engine:
  for record in iter_jsonl(a.release/'records.jsonl'):
   for color in plan['colors']:
    for mode in plan['modes']:
     name=record['position_id']+'_'+color+'_'+mode
     result=run_episode(record,color,mode,policy,engine,a.output/'episodes'/name,plan)
     results.append(result); append(a.output/'episodes.jsonl',result)
     save(a.output/'progress.json',{'episodes':len(results),'target':40,'model_calls':sum(r['model_calls'] for r in results),'latest':result['termination']})
     print(json.dumps({'episodes':len(results),'model':a.model_key,'mode':mode,'termination':result['termination'],'plies':result['accepted_plies']}),flush=True)
 assert len(results)==40
 summary={mode:{'episodes':len([r for r in results if r['mode']==mode]),'completed':sum(r['completed'] for r in results if r['mode']==mode),
  'completed_wins':sum(r['agent_win'] is True for r in results if r['mode']==mode),
  'termination':dict(Counter(r['termination'] for r in results if r['mode']==mode))} for mode in plan['modes']}
 save(a.output/'summary.json',summary); meta['status']='complete'; save(a.output/'run.json',meta); (a.output/'.succeeded').write_text('40 episodes\n')
if __name__=='__main__': main()
