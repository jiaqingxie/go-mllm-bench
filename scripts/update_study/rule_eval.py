#!/usr/bin/env python3
"""Separate raw-decoding rule-legality diagnostic; no update-task training here."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import sys
import time

from common import (append_jsonl, check_board, data_path, digest_text, fingerprint,
                    logger_for, manifest_receipt, protocol, sha256_file, utc, write_json)


def check_action(action, setup=False):
    if not isinstance(action, dict) or set(action) != {'color', 'coord'} or action['color'] not in ('B', 'W'):
        raise ValueError('Noncanonical action')
    coord=action['coord']
    if coord=='PASS' and not setup:
        return
    if not (isinstance(coord,str) and len(coord) in (2,3) and coord[0] in 'ABCDEFGHJKLMNOPQRST'
            and coord[1:].isdigit() and 1<=int(coord[1:])<=19 and coord==coord[0]+str(int(coord[1:]))):
        raise ValueError('Invalid coordinate')


def validate_case(row):
    for field in ('id','source_game_id','parent_scenario_id','previous_board','side_to_play',
                  'initial_stones','initial_side_to_play','history','rules','rule_name','proposed_move','legal'):
        if field not in row:
            raise ValueError('Missing rule-legality field: '+field)
    if type(row['legal']) is not bool or not check_board(row['previous_board']):
        raise ValueError('Invalid reference label or board')
    if row['side_to_play'] not in ('B','W') or row['initial_side_to_play'] not in ('B','W'):
        raise ValueError('Invalid player')
    if not isinstance(row['initial_stones'],list) or not isinstance(row['history'],list):
        raise ValueError('Setup/history must be explicit action lists')
    for action in row['initial_stones']:
        check_action(action, setup=True)
    for action in row['history']:
        check_action(action)
    check_action(row['proposed_move'])
    if row['proposed_move']['color']!=row['side_to_play']:
        raise ValueError('Proposed color differs from side to play')
    rules=row['rules']
    if not isinstance(rules,dict) or rules.get('ko') not in ('SIMPLE','POSITIONAL','SITUATIONAL') or type(rules.get('suicide')) is not bool:
        raise ValueError('Explicit ko and self-capture rules required')


def make_rule_prompt(row):
    """Whitelist actual state/context only; omit all labels, case names and outcomes."""
    validate_case(row)
    rules=row['rules']
    ko={'SIMPLE':'simple ko (do not recreate the board position before the immediately preceding move)',
        'POSITIONAL':'positional superko (do not recreate any earlier board position)',
        'SITUATIONAL':'situational superko (do not recreate an earlier board with the same player to move)'}[rules['ko']]
    setup=', '.join(m['color']+' '+m['coord'] for m in row['initial_stones']) or 'none (empty board)'
    history=', '.join(m['color']+' '+m['coord'] for m in row['history']) or 'none'
    suicide='allowed subject to repetition restrictions' if rules['suicide'] else 'forbidden'
    return (
        'Judge the legality of one proposed move in main-phase 19x19 Go. Do not choose an alternative move. '
        'GTP columns left-to-right: ABCDEFGHJKLMNOPQRST; rows bottom-to-top: 1 to 19. '
        'Use the actual initial setup and complete ordered move history below for repetition checks. '
        'Two consecutive passes end play. This task concerns move legality, not final scoring.\n'
        'Rule name: '+row['rule_name']+'. Ko rule: '+ko+'. Self-capture: '+suicide+'.\n'
        'Full declared rule configuration: '+json.dumps(rules,sort_keys=True,separators=(',',':'))+'.\n'
        'Komi: '+str(row.get('komi',7.5))+'. Initial player: '+row['initial_side_to_play']+'.\n'
        'Initial setup stones: '+setup+'.\n'
        'Complete ordered history after setup and before the current board: '+history+'.\n'
        'Verified current board (top-to-bottom; B=black, W=white, .=empty):\n'
        +json.dumps({'board':row['previous_board']},separators=(',',':'))+'\n'
        'Current player: '+row['side_to_play']+'. Proposed move: '+row['proposed_move']['color']+' '+row['proposed_move']['coord']+'.\n'
        'Return a JSON object with exactly one key legal and a Boolean value: true if the proposed move is legal, false otherwise. '
        'No other keys, explanations, or commentary.')


def parse_legal(response):
    obj=protocol.parse(response)
    return obj['legal'] if obj is not None and set(obj)=={'legal'} and type(obj['legal']) is bool else None


def score_rule(row,response):
    pred=parse_legal(response); gold=row['legal']; valid=pred is not None
    return dict(valid=int(valid),correct=int(valid and pred==gold),reference_legal=gold,
                predicted_legal=pred,false_accept=int(valid and pred and not gold),
                false_reject=int(valid and not pred and gold),invalid=int(not valid))


def group_scores(rows,predictions,bootstrap=2000):
    byid={p['id']:p for p in predictions}
    scored=[(r,score_rule(r,byid.get(r['id'],{}).get('response'))) for r in rows]
    def aggregate(items):
        n=len(items); pos=sum(s['reference_legal'] for _,s in items); neg=n-pos
        tp=sum(s['correct'] and s['reference_legal'] for _,s in items)
        tn=sum(s['correct'] and not s['reference_legal'] for _,s in items)
        return dict(examples=n,valid=sum(s['valid'] for _,s in items),correct=sum(s['correct'] for _,s in items),
            accuracy=sum(s['correct'] for _,s in items)/n,reference_legal=pos,reference_illegal=neg,
            always_accept_accuracy=pos/n,always_reject_accuracy=neg/n,majority_class_accuracy=max(pos,neg)/n,
            false_accept=sum(s['false_accept'] for _,s in items),false_reject=sum(s['false_reject'] for _,s in items),
            false_accept_rate=sum(s['false_accept'] for _,s in items)/neg if neg else None,
            false_reject_rate=sum(s['false_reject'] for _,s in items)/pos if pos else None,
            invalid=sum(s['invalid'] for _,s in items),
            invalid_on_legal=sum(s['invalid'] and s['reference_legal'] for _,s in items),
            invalid_on_illegal=sum(s['invalid'] and not s['reference_legal'] for _,s in items),
            balanced_accuracy=.5*(tp/pos+tn/neg) if pos and neg else None)
    result={'overall':aggregate(scored),'predictions':len(predictions),'missing':len(rows)-len(predictions)}
    for field in ('rule_name','source_game_id','parent_scenario_id'):
        groups=defaultdict(list)
        for item in scored:
            groups[item[0][field]].append(item)
        result['by_'+field]={str(key):aggregate(value) for key,value in groups.items()}
        if field in ('source_game_id','parent_scenario_id'):
            rng=random.Random(20261112); sample_groups=list(groups.values()); samples=[]
            for _ in range(bootstrap):
                sampled=[x for _ in sample_groups for x in rng.choice(sample_groups)]
                samples.append(aggregate(sampled)['accuracy'])
            samples.sort()
            result[field+'_cluster_95ci']=[samples[int(.025*(len(samples)-1))],samples[int(.975*(len(samples)-1))]] if samples else None
    parents=result['by_parent_scenario_id']
    result['all_conditions_correct_parent_rate']=sum(v['correct']==v['examples'] for v in parents.values())/len(parents)
    result['denominators']='Invalid/missing answers fail accuracy; false-accept/reject rates use all reference negatives/positives, with invalid counts separately reported.'
    return result


def load_cases(path):
    with Path(path).open() as handle:
        rows=[json.loads(line) for line in handle if line.strip()]
    if not rows or len({r['id'] for r in rows})!=len(rows):
        raise ValueError('Empty file or duplicate case IDs')
    for row in rows:
        validate_case(row)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--eval-file',default='rule_history_challenge.jsonl')
    p.add_argument('--checkpoint-dir',required=True,help='Checkpoint/adapter directory or none for frozen base')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--limit',type=int)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--max-input-tokens',type=int,default=8192)
    p.add_argument('--bootstrap',type=int,default=2000)
    a=p.parse_args()
    path=data_path(a.data_dir,a.eval_file); receipt=manifest_receipt(path,required=True); rows=load_cases(path)
    if a.limit is not None:
        if a.limit<=0:raise ValueError('Limit must be positive')
        rows=rows[:a.limit]
    if a.output_dir.exists():raise ValueError('Existing output; no implicit retry or overwrite')
    a.output_dir.mkdir(parents=True); log=logger_for(a.output_dir)
    adapter=None if a.checkpoint_dir=='none' else Path(a.checkpoint_dir).resolve()
    if adapter and (adapter/'adapter').is_dir():adapter=adapter/'adapter'
    digest=sha256_file(adapter/'adapter_model.safetensors') if adapter else None
    meta=dict(**fingerprint(),status='auditing',started_at=utc(),command=sys.argv,
        data_sha256=sha256_file(path),dataset_receipt=receipt,examples=len(rows),adapter_sha256=digest,
        model=str(a.model.resolve()),adapter=str(adapter) if adapter else None,seed=a.seed,
        task='rule_legality',training_task_for_update_adapters='conditional occupancy update; this is a separate transfer diagnostic',
        decoding='raw greedy; no legality list or token mask',max_new_tokens=64,max_input_tokens=a.max_input_tokens,
        cpu_affinity=sorted(os.sched_getaffinity(0)),CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'))
    write_json(a.output_dir/'run.json',meta)
    predictions=[]; started=time.perf_counter()
    try:
        import torch
        import transformers
        from transformers import AutoProcessor,set_seed
        processor=AutoProcessor.from_pretrained(a.model,local_files_only=True,min_pixels=200704,max_pixels=802816)
        if type(processor).__name__!='Qwen3VLProcessor':raise ValueError('Native Qwen3VLProcessor required')
        prompts=[]
        for row in rows:
            text=make_rule_prompt(row)
            turns=[{'role':'system','content':[{'type':'text','text':protocol.SYSTEM}]},
                   {'role':'user','content':[{'type':'text','text':text}]}]
            encoded=processor.apply_chat_template(turns,tokenize=True,add_generation_prompt=True,
                return_dict=True,return_tensors='pt',enable_thinking=False)
            n=int(encoded['input_ids'].shape[1])
            if n>a.max_input_tokens:raise ValueError('History truncation forbidden: '+row['id'])
            append_jsonl(a.output_dir/'prompt_audit.jsonl',dict(id=row['id'],source_game_id=row['source_game_id'],
                parent_scenario_id=row['parent_scenario_id'],prompt=text,prompt_sha256=digest_text(protocol.SYSTEM+'\n'+text),
                input_tokens=n,history_moves=len(row['history']),truncated=False))
            prompts.append(text)
        if a.dry_run:
            meta.update(status='dry-run-complete',runtime_seconds=time.perf_counter()-started,completed_at=utc())
            write_json(a.output_dir/'run.json',meta);log.info('Rule prompt/token audit complete: %s cases',len(rows));return
        import peft
        if transformers.__version__!='4.57.0' or peft.__version__!='0.17.1':raise ValueError('Frozen 4.57.0/0.17.1 overlay required')
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise ValueError('Exactly one assigned CUDA GPU required')
        set_seed(a.seed)
        from experiments.adapted_policy_20260914 import AdaptedPolicy
        policy=AdaptedPolicy(a.model,adapter,digest);meta.update(status='running',policy=policy.meta)
        write_json(a.output_dir/'run.json',meta)
        for i,(row,text) in enumerate(zip(rows,prompts)):
            base={k:row[k] for k in ('id','source_game_id','parent_scenario_id','rule_name')}
            try:
                answer=policy.generate(text,None,system=protocol.SYSTEM,max_tokens=64)
                result={**base,**answer,'metrics':score_rule(row,answer['response'])}
            except Exception as error:
                append_jsonl(a.output_dir/'predictions.jsonl',{**base,'response':None,'error':f'{type(error).__name__}: {error}'})
                raise
            append_jsonl(a.output_dir/'predictions.jsonl',result);predictions.append(result)
            log.info('rule case %s/%s valid=%s correct=%s',i+1,len(rows),result['metrics']['valid'],result['metrics']['correct'])
        write_json(a.output_dir/'scores.json',group_scores(rows,predictions,a.bootstrap))
        meta.update(status='complete',completed_at=utc(),predictions_sha256=sha256_file(a.output_dir/'predictions.jsonl'),
                    runtime_seconds=time.perf_counter()-started,independent_reload=True)
        write_json(a.output_dir/'run.json',meta)
    except BaseException as error:
        write_json(a.output_dir/'partial_scores.json',group_scores(rows,predictions,0))
        meta.update(status='failed',error=f'{type(error).__name__}: {error}',completed_at=utc())
        write_json(a.output_dir/'run.json',meta);log.exception('Rule diagnostic failed with all denominators retained');raise


if __name__=='__main__':main()
