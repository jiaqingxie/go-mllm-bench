#!/usr/bin/env python3
"""Verify all prespecified outputs exist; never select settings from their scores."""
import argparse
import json
from pathlib import Path
from common import sha256_file,utc,write_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--job-dir',type=Path,required=True)
    p.add_argument('--kind',choices=['trained','frozen'],required=True)
    a=p.parse_args()
    expected={'eval_original60':120,'eval_representative':1200,'eval_enriched':480,'eval_rule':120}
    if a.kind=='trained':expected['eval_validation']=1600
    outputs={}
    adapters=set()
    for name,count in expected.items():
        root=a.job_dir/name; run=json.loads((root/'run.json').read_text())
        records=[json.loads(line) for line in (root/'predictions.jsonl').read_text().splitlines() if line.strip()]
        if run['status']!='complete' or len(records)!=count or any(r.get('error') for r in records):
            raise ValueError('Incomplete prespecified panel: '+name)
        adapters.add(run.get('adapter_sha256'))
        outputs[name]={'requests':len(records),'run_sha256':sha256_file(root/'run.json'),
                       'scores_sha256':sha256_file(root/'scores.json'),
                       'predictions_sha256':sha256_file(root/'predictions.jsonl')}
    if len(adapters)!=1:raise ValueError('Panels do not share one checkpoint')
    if a.kind=='trained':
        training=json.loads((a.job_dir/'train/run.json').read_text())
        if training['global_step']!=500 or training['examples']!=8000 or training['adapter_sha256'] not in adapters:
            raise ValueError('Training/reload identity mismatch')
    write_json(a.job_dir/'job_complete.json',{'status':'complete','completed_at':utc(),'kind':a.kind,
        'requests':sum(expected.values()),'panels':outputs,'adapter_sha256':next(iter(adapters)),
        'validation_controls_omitted':a.kind=='frozen',
        'selection':'All prespecified panels retained; no settings or checkpoints selected using test scores.'})


if __name__=='__main__':main()
