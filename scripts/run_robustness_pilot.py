#!/usr/bin/env python3
"""396 fixed requests per base model, no implicit retry, no training."""
import argparse
import json
from pathlib import Path
from go_mllm_bench import protocol_v02 as protocol
from go_mllm_bench.utils import iter_jsonl,sha256_file
import report_scoring_v02 as scoring
from experiments.native_policy import NativePolicy
from experiments.board_variants import point_transform,move_transform,board_transform


def summarize(records,rows):
    result={'games':12,'requests':len(rows),'variants':{},'equivariance':{},
        'qualification':'Game units=12. Inverse-output agreement is not accuracy. D4_0 is the newly rendered control, not source images.'}
    lookup={(r['source_position_id'],r['variant'],r['cell']):r for r in rows}
    for variant in dict.fromkeys(r['variant'] for r in records):
        refs=[r for r in records if r['variant']==variant]; result['variants'][variant]={}
        for cell in ('board:image','last_move:image','katago:image'):
            selected=[r for r in rows if r['variant']==variant and r['cell']==cell]
            result['variants'][variant][cell]=scoring.score(refs,selected,cell.split(':')[0])['metrics']
        if variant.startswith('d4_'):
            sym=int(variant[-1]); inv=next(s for s in range(8) if all(point_transform(*point_transform(r,c,sym),s)==(r,c) for r,c in ((0,0),(0,18),(18,0))))
            result['equivariance'][variant]={}
            for cell in ('board:image','last_move:image','katago:image'):
                valid=equal=0; task=cell.split(':')[0]
                for record in refs:
                    a=protocol.parse(lookup[record['source_position_id'],'d4_0',cell]['response'])
                    b=protocol.parse(lookup[record['source_position_id'],variant,cell]['response'])
                    if not(scoring.valid_schema(a,task) and scoring.valid_schema(b,task)): continue
                    valid+=1
                    if task=='board': equal+=board_transform(b['board'],inv)==a['board']
                    else:
                        key='last_move' if task=='last_move' else 'best_move'
                        equal+=move_transform(b[key],inv)==move_transform(a[key],0)
                result['equivariance'][variant][cell]={'both_valid':valid,'equal':equal,'total':12}
    return result


def main():
    p=argparse.ArgumentParser(); p.add_argument('--release',required=True); p.add_argument('--model',required=True)
    p.add_argument('--output',required=True); p.add_argument('--dry-run',action='store_true'); args=p.parse_args()
    release=Path(args.release); out=Path(args.output); manifest=json.loads((release/'manifest.json').read_text())
    assert manifest['games']==12 and manifest['records']==132
    assert sha256_file(release/'records.jsonl')==manifest['records_sha256']
    records=list(iter_jsonl(release/'records.jsonl')); matrix=[]
    for r in records:
        assert sha256_file(release/r['image_path'])==r['image_sha256']
        for cell in manifest['cells']:
            text,image=protocol.prompt(r,*cell.split(':'),release); matrix.append((r,cell,text,image))
    assert len(matrix)==396
    if args.dry_run: print(json.dumps({'requests':len(matrix),'games':12})); return
    if out.exists(): raise ValueError('Existing output, never silently rerun')
    policy=NativePolicy(args.model); out.mkdir(parents=True)
    meta=dict(policy.meta,manifest_sha256=sha256_file(release/'manifest.json'),runner_sha256=sha256_file(__file__),requests=396,status='running')
    (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n'); rows=[]
    for record,cell,text,image in matrix:
        task,modality=cell.split(':')
        row={k:record[k] for k in ('position_id','source_position_id','variant','symmetry')}
        row.update(cell=cell,task=task,modality=modality)
        try: row.update(policy.generate(text,image,max_tokens=protocol.BUDGETS[task]))
        except Exception as exc: row.update(response=None,error=type(exc).__name__+': '+str(exc))
        rows.append(row)
        with (out/'predictions.jsonl').open('a') as f: f.write(json.dumps(row)+'\n'); f.flush()
        progress={'completed':len(rows),'target':396,'variant':record['variant'],'cell':cell,'error':row.get('error')}
        (out/'progress.json').write_text(json.dumps(progress)+'\n'); print(json.dumps(progress),flush=True)
        if row.get('error'): raise RuntimeError('Retained computation failure; no retry')
    (out/'summary.json').write_text(json.dumps(summarize(records,rows),indent=2)+'\n')
    meta['status']='complete'; (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n'); (out/'.succeeded').write_text('complete\n')


if __name__=='__main__': main()
