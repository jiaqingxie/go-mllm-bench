#!/usr/bin/env python3
"""Frozen marker + robustness matrix: 1356 requests per model, no retries."""
import argparse,json,hashlib
from pathlib import Path
from go_mllm_bench.utils import sha256_file,iter_jsonl
from go_mllm_bench import protocol_v02 as protocol
from experiments.adapted_policy_20260914 import AdaptedPolicy
from experiments.marker_probe_20260914 import PROMPT

def matrix(release):
    for r in iter_jsonl(release/'marker_records.jsonl'):
        image=release/r['image_path'];assert sha256_file(image)==r['image_sha256']
        for task in ['marker_probe','board']:
            text=PROMPT if task=='marker_probe' else protocol.prompt(r,'board','image',release)[0]
            yield r,'marker',task,text,image,256 if task=='marker_probe' else 1024
    for r in iter_jsonl(release/'robustness/records.jsonl'):
        for task in ['board','last_move','katago']:
            text,image=protocol.prompt(r,task,'image',release/'robustness');assert sha256_file(image)==r['image_sha256']
            yield r,'robustness',task,text,image,protocol.BUDGETS[task]

def main():
    p=argparse.ArgumentParser();p.add_argument('--release',required=True);p.add_argument('--output',required=True);p.add_argument('--model-key',required=True);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    release=Path(a.release);m=json.loads((release/'manifest.json').read_text())
    for f,h in m['files_sha256'].items():assert sha256_file(release/f)==h,f
    requests=list(matrix(release));assert len(requests)==1356
    if a.dry_run:print(json.dumps({'requests':len(requests),'marker':960,'robustness':396}));return
    out=Path(a.output);assert not out.exists();out.mkdir(parents=True)
    spec=m['models'][a.model_key];policy=AdaptedPolicy(spec['model'],spec['adapter'],spec['adapter_sha256'])
    meta=dict(policy.meta,model_key=a.model_key,manifest_sha256=sha256_file(release/'manifest.json'),runner_sha256=sha256_file(__file__),requests=len(requests),status='running')
    (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n')
    for i,(r,study,task,text,image,budget) in enumerate(requests):
        row={k:r[k] for k in ['position_id','source_position_id','variant']};row.update(study=study,task=task,modality='image',cell=task+':image',max_tokens=budget)
        try:row.update(policy.generate(text,image,system=protocol.SYSTEM,max_tokens=budget))
        except Exception as e:row.update(response=None,error=type(e).__name__+': '+str(e))
        with (out/'predictions.jsonl').open('a') as f:f.write(json.dumps(row)+'\n');f.flush()
        progress=dict(completed=i+1,target=len(requests),study=study,task=task,error=row.get('error'));(out/'progress.json').write_text(json.dumps(progress)+'\n');print(json.dumps(progress),flush=True)
        if row.get('error'):raise RuntimeError('Retained computation error; no automatic retry')
    meta['status']='complete';(out/'run.json').write_text(json.dumps(meta,indent=2)+'\n');(out/'.succeeded').write_text('complete\n')
if __name__=='__main__':main()
