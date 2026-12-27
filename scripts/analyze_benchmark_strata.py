#!/usr/bin/env python3
"""Exploratory strata and chance baselines from a saved 300-game report."""
import argparse
import json
from pathlib import Path
import numpy as np
from go_mllm_bench import protocol_v02 as protocol
from go_mllm_bench.utils import iter_jsonl,sha256_file
import report_scoring_v02 as scoring


def main():
    p=argparse.ArgumentParser(); p.add_argument('--report',required=True)
    p.add_argument('--records', type=Path, help='Path to the 300-game records.jsonl')
    p.add_argument('--output',required=True); args=p.parse_args()
    source=Path(args.report); out=Path(args.output)
    if out.exists():
        raise ValueError('New snapshot required')
    report=json.loads((source/'report.json').read_text())
    root=Path(__file__).resolve().parents[1]
    record_path=args.records or root/'datasets/go-mllm-bench/benchmark/go_mllm_bench_300/records.jsonl'
    if args.records is None and not record_path.exists():
        record_path=root/'artifacts/go_mllm_bench_v1/records.jsonl'
    if sha256_file(record_path)!=report['records_sha256']:
        raise ValueError('Benchmark records do not match the saved report')
    records=list(iter_jsonl(record_path))
    groups={
        'opening':[r for r in records if r['move_number']<=80],
        'middle':[r for r in records if 80<r['move_number']<=180],
        'late':[r for r in records if r['move_number']>180],
        'black':[r for r in records if r['to_play']=='B'],
        'white':[r for r in records if r['to_play']=='W'],
        'teacher_list_1_2':[r for r in records if len(r['target']['top_moves'])<=2],
        'teacher_list_3_5':[r for r in records if len(r['target']['top_moves'])>=3],
        'human_teacher_agree':[r for r in records if r['human_next_move']==r['target']['best_move']],
        'human_teacher_disagree':[r for r in records if r['human_next_move']!=r['target']['best_move']]}
    details={}; phase_rows=[]; failures={}
    for slug,model in report['models'].items():
        if not model.get('reportable',model['complete']):
            continue
        details[slug]={}; failures[slug]={}
        for cell in protocol.CELLS:
            task=cell.split(':')[0]
            rows=list(iter_jsonl(source/'merged_predictions'/slug/(cell.replace(':','_')+'.jsonl')))
            real=[r for r in rows if not r.get('reporting_placeholder')]
            for name,subset in groups.items():
                ids={r['position_id'] for r in subset}
                details[slug].setdefault(name,{})[cell]=scoring.score(subset,[r for r in real if r['position_id'] in ids],task)['metrics']
            by_id={r['position_id']:r for r in rows}
            counts=dict.fromkeys(('transport_missing','invalid_json','invalid_schema','valid_wrong','valid_correct'),0)
            indicator={'board':'exact_board_accuracy','last_move':'last_move_accuracy',
                       'human':'human_next_move_accuracy','katago':'teacher_top5_hit'}[task]
            for record in records:
                row=by_id[record['position_id']]; obj=protocol.parse(row.get('response'))
                if row.get('reporting_placeholder'):
                    category='transport_missing'
                elif obj is None:
                    category='invalid_json'
                elif not scoring.valid_schema(obj,task):
                    category='invalid_schema'
                elif protocol.score([record],[row],task)['metrics'][indicator]:
                    category='valid_correct'
                else:
                    category='valid_wrong'
                counts[category]+=1
            assert sum(counts.values())==300
            failures[slug][cell]=counts
        name=model['name']+('$^{\\dagger}$' if slug=='gemini' else '')
        for phase in ('opening','middle','late'):
            m=details[slug][phase]
            phase_rows.append(name+' & '+phase+' & 100 & '+
                ' & '.join(f'{100*v:.1f}' for v in [m['last_move:image']['last_move_accuracy'],m['katago:image']['teacher_top5_hit'],m['katago:board_text']['teacher_top5_hit']])+r' \\')
    anchors={'uniform_legal_move_expected_teacher_hit':float(np.mean([
                len(set(r['target']['top_moves'])&set(r['legal_moves']))/len(r['legal_moves']) for r in records])),
             'uniform_legal_move_expected_human_accuracy':float(np.mean([1/len(r['legal_moves']) for r in records])),
             'definition':'Analytic expectation over replay-verified legal moves INCLUDING PASS; no model/engine call',
             'legal_move_min':min(len(r['legal_moves']) for r in records),
             'legal_move_max':max(len(r['legal_moves']) for r in records)}
    result={'report_sha256':sha256_file(source/'report.json'),'script_sha256':sha256_file(__file__),
            'stratum_counts':{k:len(v) for k,v in groups.items()},'models':details,'failure_taxonomy':failures,
            'anchors':anchors,'inference_calls':0,
            'qualification':'Exploratory descriptive breakdown; tiny strata/multiplicity preclude significance claims'}
    out.mkdir(parents=True)
    (out/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    (out/'phase_rows.tex').write_text('\n'.join(phase_rows)+'\n')
    print(json.dumps({'models':list(details),'anchors':anchors,'inference_calls':0}))


if __name__=='__main__':
    main()
