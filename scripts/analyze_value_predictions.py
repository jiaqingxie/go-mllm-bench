#!/usr/bin/env python3
"""Immutable, inference-free teacher-value diagnostics; never outcome calibration."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from go_mllm_bench import protocol_v02 as protocol
from go_mllm_bench.utils import iter_jsonl, sha256_file
import report_scoring_v02 as scoring
from report_training_study import completed_validation, RUNTIME

ROOT = Path(__file__).resolve().parents[1]


def describe_values(records, predictions, constants):
    refs = {r['position_id']: r for r in records}
    if len(refs) != len(records) or len(predictions) != len({r['position_id'] for r in predictions}):
        raise ValueError('Duplicate IDs')
    if any(r['position_id'] not in refs for r in predictions):
        raise ValueError('Unknown ID')
    valid = []
    for row in predictions:
        obj = protocol.parse(row.get('response'))
        if not row.get('reporting_placeholder') and not row.get('error') and scoring.valid_schema(obj, 'katago'):
            valid.append((refs[row['position_id']], obj))
    result = {'n': len(records), 'valid': len(valid), 'coverage': len(valid)/len(records)}
    if not valid:
        return result
    p = np.array([o['black_winrate'] for _, o in valid], float)
    y = np.array([r['target']['black_winrate'] for r, _ in valid], float)
    ps = np.array([o['black_score_lead'] for _, o in valid], float)
    ys = np.array([r['target']['black_score_lead'] for r, _ in valid], float)
    error = abs(p-y)
    result.update(mae=float(error.mean()), rmse=float(np.sqrt(np.mean((p-y)**2))),
        missing_as_one_mae=float((sum(error)+len(records)-len(valid))/len(records)),
        prediction_std=float(p.std()), teacher_std_on_valid=float(y.std()),
        prediction_quantiles=np.quantile(p, [0,.25,.5,.75,1]).tolist(),
        teacher_quantiles_on_valid=np.quantile(y, [0,.25,.5,.75,1]).tolist(),
        exactly_half=int(sum(p == .5)), within_005_of_half=int(sum(abs(p-.5)<=.05)),
        saturated=int(sum((p<=.05)|(p>=.95))),
        pearson=None if p.std()<1e-12 or y.std()<1e-12 else float(np.corrcoef(p,y)[0,1]),
        score_mae=float(np.mean(abs(ps-ys))), score_zero_mae_on_same_valid=float(np.mean(abs(ys))),
        score_train_median_mae_on_same_valid=float(np.mean(abs(constants['score_median']-ys))))
    rng = np.random.default_rng(42)
    indexes = rng.integers(0, len(valid), size=(10000, len(valid)))
    result['constant_comparisons'] = {}
    for label, value in [('half', .5), ('training_mean', constants['win_mean']), ('training_median', constants['win_median'])]:
        delta = error-abs(value-y)
        result['constant_comparisons'][label] = {'prediction': value,
            'mae_on_same_valid': float(np.mean(abs(value-y))),
            'model_minus_constant_mae': float(delta.mean()),
            'paired_game_bootstrap95': np.quantile(delta[indexes].mean(1), [.025,.975]).tolist(),
            'mae_on_all_records': float(np.mean([abs(value-r['target']['black_winrate']) for r in records]))}
    result['teacher_value_bins'] = []
    for lo, hi in [(0,.1),(.1,.4),(.4,.6),(.6,.9),(.9,1.0000001)]:
        selected=(y>=lo)&(y<hi)
        result['teacher_value_bins'].append({'range':[lo,min(hi,1)], 'n_valid':int(sum(selected)),
            'mae':float(error[selected].mean()) if selected.any() else None,
            'prediction_mean':float(p[selected].mean()) if selected.any() else None})
    result['prediction_bins_against_teacher'] = []
    for i in range(10):
        selected=(p>=i/10)&(p<(i+1)/10 if i<9 else p<=1)
        result['prediction_bins_against_teacher'].append({'bin':i,'n':int(sum(selected)),
            'prediction_mean':float(p[selected].mean()) if selected.any() else None,
            'teacher_mean':float(y[selected].mean()) if selected.any() else None})
    result['phase_mae'] = {}
    for phase in ('opening','middle','late'):
        selected=np.array([('opening' if r['move_number']<=80 else 'middle' if r['move_number']<=180 else 'late')==phase for r,_ in valid])
        result['phase_mae'][phase]={'n_valid':int(sum(selected)), 'mae':float(error[selected].mean()) if selected.any() else None}
    return result


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',required=True)
    parser.add_argument('--study-report', required=True); args=parser.parse_args()
    out=Path(args.output)
    if out.exists(): raise ValueError('New snapshot required')
    report_dir=ROOT/'artifacts/reports/bench300_20260906_v4'
    benchmark=json.loads((report_dir/'report.json').read_text())
    record_path=ROOT/'artifacts/go_mllm_bench_v1/records.jsonl'
    assert sha256_file(record_path)==benchmark['records_sha256']
    records=list(iter_jsonl(record_path))
    training_path=ROOT/'artifacts/training_scale20k_v1_20260906/train_records.jsonl'
    train=list(iter_jsonl(training_path))
    constants={'win_mean':float(np.mean([r['target']['black_winrate'] for r in train])),
        'win_median':float(np.median([r['target']['black_winrate'] for r in train])),
        'score_median':float(np.median([r['target']['black_score_lead'] for r in train])),
        'source':'20k training labels only, never fitted on benchmark/validation',
        'source_sha256':sha256_file(training_path),'n':len(train)}
    result={'role':'exploratory value agreement with fixed KataGo teacher, NOT actual outcome calibration',
        'new_inference_calls':0,'constants':constants,'benchmark300':{},'development120':{},
        'report_sha256':sha256_file(report_dir/'report.json'),'builder_sha256':sha256_file(__file__),
        'study_report_sha256':sha256_file(args.study_report),'sources':{},
        'qualification':'Schema-gated coverage; compare baselines on identical valid IDs and also report their full-cohort MAE. Paired intervals exploratory, not training-seed uncertainty. Probabilities are Black-relative; score errors in Go points.'}
    for slug, model in benchmark['models'].items():
        if not model.get('reportable',model['complete']): continue
        result['benchmark300'][slug]={}
        for modality in ('image','board_text','sgf'):
            cell='katago:'+modality; path=report_dir/'merged_predictions'/slug/('katago_'+modality+'.jsonl')
            assert sha256_file(path)==model['merged_prediction_sha256'][cell]
            rows=list(iter_jsonl(path)); assert len(rows)==300
            by_id={r['position_id']:r for r in records}
            for row in rows:
                if row.get('reporting_placeholder'): continue
                prompt,_=protocol.prompt(by_id[row['position_id']],'katago',modality,record_path.parent)
                assert row['prompt_sha256']==hashlib.sha256((protocol.SYSTEM+'\n'+prompt).encode()).hexdigest()
            result['benchmark300'][slug][modality]=describe_values(records,rows,constants)
            result['sources'][slug+':'+modality]=sha256_file(path)
    study=json.loads(Path(args.study_report).read_text())
    release=ROOT/'artifacts/training_pilot_2k_v1_20260906'
    base=RUNTIME/'artifacts/runs/pilot2k_v1_B0_val120_0906'
    base_meta=json.loads((base/'run.json').read_text())
    for label, source in study['complete'].items():
        if label=='B0': path=base; rel=release; arm=seed=None
        else:
            scale,arm,seed_label=label.split(':'); seed=int(seed_label[4:])
            folder={'2k':'pilot2k_v1_0906','8k':'scale8k_v1_0906','20k':'scale20k_3seed_v1_0906'}[scale]
            rel=ROOT/'artifacts'/({'2k':'training_pilot_2k_v1_20260906','8k':'training_scale8k_v1_20260906','20k':'training_scale20k_v1_20260906'}[scale])
            path=RUNTIME/'checkpoints'/folder/arm
            if scale=='20k': path/=seed_label
            path/='validation'
        audited,_=completed_validation(path,rel,base_meta,arm,seed)
        assert audited['source_sha256']==source['source_sha256']
        refs=list(iter_jsonl(rel/'validation/records.jsonl')); rows=list(iter_jsonl(path/'predictions.jsonl'))
        result['development120'][label]={m:describe_values(refs,[r for r in rows if r['cell']=='katago:'+m],constants) for m in ('image','board_text','sgf')}
        result['sources'][label]=source['source_sha256']
    out.mkdir(parents=True)
    (out/'analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    lines=['# Value prediction diagnostics (no new inference)', '',
        'Teacher agreement, not calibration against actual game outcomes. MAE in percentage points; half-count among schema-valid answers.', '',
        '| Cohort/model | Valid/N | MAE | Constant 0.5 MAE (same IDs) | Exactly 0.5 | Prediction SD |','|---|---:|---:|---:|---:|---:|']
    for cohort in ('benchmark300','development120'):
        for name,cells in result[cohort].items():
            m=cells['image']; lines.append(f"| {cohort}/{name} | {m['valid']}/{m['n']} | {100*m['mae']:.2f} | {100*m['constant_comparisons']['half']['mae_on_same_valid']:.2f} | {m['exactly_half']} | {m['prediction_std']:.4f} |")
    lines+=['',result['qualification'],'','All three modalities, target-value/phase bins, score-error baselines and paired intervals are in analysis.json.']
    (out/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__=='__main__': main()
