#!/usr/bin/env python3
"""Paired, stratified game bootstrap; full-denominator and coverage accounting."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import numpy as np

from common import digest, lines, load, save, sha, verify_files
from study import ARMS, quality_rows


def stratum(ref):
    n=ref['move_number']
    return ('opening' if n<=80 else 'middle' if n<=180 else 'late')+':'+ref['to_play']


def bootstrap_indices(refs, replicates=10000):
    groups=defaultdict(list)
    if len({r['game_id'] for r in refs}) != len(refs):
        raise ValueError('One position per source game is required')
    for i,r in enumerate(refs):
        groups[stratum(r)].append(i)
    rng=np.random.Generator(np.random.PCG64(20261112))
    # Draw per sorted stratum; preserve the frozen record order within each stratum.
    return np.concatenate([rng.choice(indices,size=(replicates,len(indices)),replace=True)
                           for _,indices in sorted(groups.items())],axis=1)


def interval(values):
    finite=values[np.isfinite(values)]
    return {'ci95':np.quantile(finite,[.025,.975],method='linear').tolist() if len(finite) else None,
            'finite_draws':len(finite),'undefined_draws':len(values)-len(finite)}


def summarize(rows, refs, draws):
    n=len(refs); ids=[r['position_id'] for r in refs]
    mapping={(r['position_id'],r['state']):r for r in rows}
    if set(mapping)!={(p,a) for p in ids for a in ARMS} or len(mapping)!=len(rows):
        raise ValueError('All cohort memberships required once')
    arms={}; arrays={}; strata=[]
    oracle={p:mapping[(p,'oracle')] for p in ids}
    for a in ARMS:
        rr=[mapping[(p,a)] for p in ids]
        unknown=sum(r['acceptable'] is None for r in rr)
        success=sum(r['acceptable'] is True for r in rr)
        record={'denominator':n,'acceptable_known_successes':success,'acceptable_unknown':unknown,
                'acceptable_rate':success/n if unknown==0 else None,
                'acceptable_bounds':[success/n,(success+unknown)/n],
                'primary_complete':unknown==0,'quality_coverage_count':sum(r['quality_available'] for r in rr),
                'failure_categories':dict(__import__('collections').Counter(r['policy_status'] for r in rr))}
        values={
            'setup_coverage':np.array([r['setup_admissible'] for r in rr],float),
            'valid_policy_return':np.array([np.nan if r['policy_status']=='pending_policy' else float(r['policy_status']=='completed') for r in rr]),
            'true_state_legality':np.array([np.nan if r['policy_status']=='pending_policy' else float(r['true_legal']) for r in rr]),
            'hit1':np.array([np.nan if r['policy_status']=='pending_policy' else float(r['policy_move']==r['reference_move']) if r['policy_move'] is not None and r['reference_move'] is not None else (np.nan if r['setup_admissible'] and r['reference_move'] is None else 0.) for r in rr]),
            'hit5':np.array([np.nan if r['policy_status']=='pending_policy' else float(r['policy_move'] in r['reference_top5']) if r['policy_move'] is not None and r['reference_move'] is not None else (np.nan if r['setup_admissible'] and r['reference_move'] is None else 0.) for r in rr]),
            'oracle_action_agreement':np.array([np.nan if r['policy_status']=='pending_policy' else float(r['policy_move']==oracle[r['position_id']]['policy_move']) if r['policy_move'] is not None and oracle[r['position_id']]['policy_move'] is not None else (np.nan if r['setup_admissible'] and oracle[r['position_id']]['policy_move'] is None else 0.) for r in rr]),
            'acceptable':np.array([float(r['acceptable']) if r['acceptable'] is not None else np.nan for r in rr]),
            'score_gap':np.array([r['score_gap'] if r['score_gap'] is not None else np.nan for r in rr]),
            'win_gap_pp':np.array([r['win_gap_pp'] if r['win_gap_pp'] is not None else np.nan for r in rr])}
        arrays[a]=values;record['metrics']={}
        for key,v in values.items():
            continuous=key in ('score_gap','win_gap_pp')
            if continuous:
                mask=np.isfinite(v);count=int(mask.sum());sample=v[draws]
                den=np.isfinite(sample).sum(axis=1)
                means=np.divide(np.nansum(sample,axis=1),den,out=np.full(len(draws),np.nan),where=den>0)
                record['metrics'][key]={'mean':float(v[mask].mean()) if count else None,
                    'median':float(np.median(v[mask])) if count else None,'eligible_count':count,'coverage':count/n,
                    'denominator':'only quality-available rows, explicitly conditional',**interval(means)}
            else:
                record['metrics'][key]={'mean':float(v.mean()) if np.isfinite(v).all() else None,
                    'denominator':n,'missing':int((~np.isfinite(v)).sum()),**interval(v[draws].mean(axis=1))}
        for name,mask in (
                ('setup_admissible_intersection',np.array([r['setup_admissible'] and oracle[r['position_id']]['setup_admissible'] for r in rr])),
                ('upstream_board_exact',np.array([r['upstream_valid'] and r['upstream_exact'] for r in rr])),
                ('upstream_board_inexact',np.array([r['upstream_valid'] and not r['upstream_exact'] for r in rr]))):
            selected=[r for r,m in zip(rr,mask) if m];count=len(selected)
            succ=sum(r['acceptable'] is True for r in selected);missing=sum(r['acceptable'] is None for r in selected)
            strata.append({'arm':a,'stratum':name,'selected_denominator':count,
                'acceptable_rate':succ/count if count and not missing else None,
                'acceptable_bounds':[succ/count,(succ+missing)/count] if count else None,
                'quality_count':sum(r['quality_available'] for r in selected)})
        arms[a]=record
    contrasts=[]
    for a,b in (('B2','oracle'),('B3','oracle'),('B3','B2')):
        for metric in arrays[a]:
            va,vb=arrays[a][metric],arrays[b][metric]
            diff=va-vb;conditional=metric in ('score_gap','win_gap_pp')
            mask=np.isfinite(diff)
            if conditional:
                sample=diff[draws];den=np.isfinite(sample).sum(axis=1)
                replicates=np.divide(np.nansum(sample,axis=1),den,out=np.full(len(draws),np.nan),where=den>0)
                mean=float(diff[mask].mean()) if mask.any() else None
            else:
                replicates=diff[draws].mean(axis=1);mean=float(diff.mean()) if mask.all() else None
            contrasts.append({'contrast':a+'-'+b,'metric':metric,'estimate':mean,
                'primary':metric=='acceptable' and b=='oracle','paired_denominator':int(mask.sum()) if conditional else n,
                'quality_pair_coverage':float(mask.mean()) if conditional else None,**interval(replicates)})
    return {'arms':arms,'contrasts':contrasts,'descriptive_strata':strata,
            'bootstrap':{'replicates':len(draws),'seed':20261112,'generator':'NumPy PCG64',
             'unit':'source game','stratified':True,'paired_across_all_arms':True,
             'stratum_counts':dict(__import__('collections').Counter(stratum(r) for r in refs)),
             'no_search_seed_uncertainty':True},
            'complete_primary':all(v['primary_complete'] for v in arms.values())}


def write_report(out, rows, refs, accepted):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    draws=bootstrap_indices(refs)
    np.savez_compressed(out/'paired_stratified_draws.npz',indices=draws,game_ids=np.array([r['game_id'] for r in refs]))
    report=summarize(rows,refs,draws)
    report.update(accepted_run=bool(accepted),scope='additional specialist self-evaluation; original development-exposed300',
                  draws_sha256=sha(out/'paired_stratified_draws.npz'))
    save(out/'summary.json',report)
    save(out/'item_metrics.json',rows)
    keys=['position_id','game_id','state','upstream_valid','upstream_exact','setup_admissible','policy_status',
          'policy_move','reference_move','true_legal','quality_available','score_gap','win_gap_pp','acceptable']
    with (out/'items.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
    if accepted and report['complete_primary']:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(5.3,3.5))
        vals=[report['arms'][a]['acceptable_rate']*100 for a in ARMS]
        cis=np.array([report['arms'][a]['metrics']['acceptable']['ci95'] for a in ARMS])*100
        # Percentile bounds can fall to one side of the estimate in tiny smoke fixtures.
        ax.bar(ARMS,vals,color=['#41586b','#b87549','#4b8f80'])
        for i,(lo,hi) in enumerate(cis):ax.plot([i,i],[lo,hi],color='black',lw=1.2)
        ax.set(ylabel='Acceptable true-state action (%)',ylim=(0,100),title='Fixed KataGo occupancy policy · 4096 visits')
        ax.spines[['top','right']].set_visible(False);fig.tight_layout()
        fig.savefig(out/'acceptable_rate.png',dpi=200);fig.savefig(out/'acceptable_rate.pdf');plt.close(fig)
    return report
