#!/usr/bin/env python3
"""CPU engineering smoke: original prompt parity, masks, grammar, strict scoring."""
import argparse
import json
from pathlib import Path
import time

from common import (collate, encode, fingerprint, logger_for, make_prompt, messages,
                    original_tracking_rows, protocol, score_one, summarize, target, utc, write_json)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--original-tracking', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a=p.parse_args()
    if a.output_dir.exists():
        raise ValueError('Existing test output')
    a.output_dir.mkdir(parents=True)
    log=logger_for(a.output_dir)
    start=time.perf_counter()
    checks=[]
    fingerprint()
    records=original_tracking_rows(a.original_tracking)
    assert len(records)==60
    checks.append('all 60 original oracle prompts byte-identical')
    row=records[0]
    correct=score_one(row,target(row))
    assert correct['exact']==correct['valid']==1 and correct['changed_correct']==correct['changed_total']
    stale=score_one(row,json.dumps({'board':row['previous_board']}))
    assert stale['stale_copy']==1 and stale['changed_correct']==0
    for invalid in ('```json\n'+target(row)+'\n```', '{"board":[],"board":[]}', '{"board":[]}', None,
                    target(row)[:-1]+',"extra":0}', '{"board":NaN}'):
        score=score_one(row,invalid)
        assert score['valid']==0 and score['cells_correct']==0 and score['changed_correct']==0
    checks.append('strict invalid-denominator scoring and stale-copy diagnostic')
    score=summarize(records, [{'id':r['id'],'response':target(r)} for r in records], 100)
    assert score['exact']==1 and score['source_games']==6 and score['exact_game_cluster_bootstrap_95ci']==[1.,1.]
    missing=summarize(records, [], 0)
    assert missing['missing']==60 and missing['exact']==0
    checks.append('game-cluster aggregation and missing predictions retained')
    import torch
    import transformers
    from transformers import AutoProcessor
    processor=AutoProcessor.from_pretrained(a.model,local_files_only=True,min_pixels=200704,max_pixels=802816)
    if type(processor).__name__!='Qwen3VLProcessor':
        raise ValueError('CPU test requires the frozen native Qwen3VLProcessor, not a tokenizer fallback')
    encoded=[]; audits=[]
    for r in records[:4]:
        tensors,audit=encode(r,processor)
        encoded.append(tensors); audits.append(audit)
        labels=tensors['labels'][0]
        assert torch.all(labels[:audit['prompt_tokens']]==-100)
        assert torch.equal(labels[audit['prompt_tokens']:],tensors['input_ids'][0,audit['prompt_tokens']:])
    batch=collate(encoded,processor.tokenizer.pad_token_id)
    assert torch.all(batch['labels'][batch['attention_mask']==0]==-100)
    assert sum(x['supervised_tokens'] for x in audits)==int((batch['labels']!=-100).sum())
    try:
        encode(row,processor,max_length=8)
    except ValueError as error:
        assert 'Truncation forbidden' in str(error)
    else:
        raise AssertionError('Overlength sample was accepted')
    checks.append('native inference/train prefix parity, assistant-only/EOS masks, padding masks, truncation rejection')
    from experiments.format_controls_20260926 import BoardGrammar
    generation=json.loads((a.model/'generation_config.json').read_text())
    eos=generation['eos_token_id']; eos=eos[0] if isinstance(eos,list) else eos
    grammar=BoardGrammar(processor.tokenizer,eos)
    for r in records[:4]:
        tokens=processor.tokenizer.encode(target(r),add_special_tokens=False)
        state=0
        for token in tokens:
            state=grammar.transitions[state][token]
        assert state==grammar.end and grammar.transitions[state][eos]==grammar.end
    assert grammar.advance_text(0,'{"board":["X') is None
    impossible={**row,'next_board':['B'*19]*19}
    assert grammar.advance_text(0,target(impossible))==grammar.end
    checks.append('frozen syntax grammar accepts correct and impossible boards; no legality access')
    result={'status':'passed','engineering_only':True,'completed_at':utc(), 'checks':checks,
            'native_processor':type(processor).__name__,'transformers':transformers.__version__,
            'torch':torch.__version__,'audits':audits,'grammar':grammar.meta,
            'elapsed_seconds':time.perf_counter()-start,**fingerprint()}
    write_json(a.output_dir/'result.json',result)
    log.info('CPU smoke passed: %s checks in %.2fs',len(checks),result['elapsed_seconds'])


if __name__=='__main__':
    main()
