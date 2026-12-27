#!/usr/bin/env python3
"""Explicitly gated engine execution from a reviewed, immutable offline plan."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from common import REPO, digest, lines, load, save, sha, utc, verify_files, write_lines
from study import cached_for, select_actions, quality_rows
from transport import run_queries, verify_result
from analyze import write_report


def same_or_save(path, value):
    if Path(path).exists():
        if load(path) != value:
            raise ValueError('Frozen run artifact changed: '+str(path))
    else:
        save(path,value)


def runtime_signature(runtime):
    return {k:v for k,v in runtime.items() if k.endswith('_sha256') or k in ('backend','concurrency')}


def validate_plan(plan, expected):
    if sha(plan/'manifest.json') != expected:
        raise ValueError('Reviewed manifest SHA does not match')
    m=load(plan/'manifest.json')
    verify_files(plan,m['files_sha256'])
    if REPO.resolve() != (plan/'repo').resolve():
        raise ValueError('Execute the frozen plan/repo/run.py entry point')
    runtime=load(plan/'runtime.json')
    for field in ('binary','launcher','network','config'):
        if sha(runtime[field]) != runtime[field+'_sha256']:
            raise ValueError('Runtime drift: '+field)
    for path,h in runtime['bundled_library_sha256'].items():
        if sha(path)!=h:
            raise ValueError('Bundled engine library drift')
    if digest(runtime)!=m['runtime_namespace']:
        raise ValueError('Runtime namespace drift')
    return m,runtime


def stage(queries, name, out, runtime, namespace, cache=None):
    results,provenance=cached_for(queries,cache or {})
    same_or_save(out/(name+'_cache_receipts.json'),provenance)
    uncached=[q for q in queries if q['id'] not in results]
    same_or_save(out/(name+'_request_plan.json'),{'all_queries':queries,'dispatch_queries':uncached,
                                               'cached_ids':sorted(results),'namespace':namespace})
    if uncached:
        results.update(run_queries(uncached,out/name,runtime,namespace))
    if set(results)!={q['id'] for q in queries}:
        raise ValueError('Incomplete stage')
    for q in queries:verify_result(q,results[q['id']])
    same_or_save(out/(name+'_accepted_results.json'),results)
    return results


def execute(plan,out,expected,smoke_receipt=None):
    m,runtime=validate_plan(plan,expected)
    engineering=m['scope']=='engineering_only'
    if not engineering:
        if smoke_receipt is None:
            raise ValueError('Accepted disjoint engineering smoke receipt required')
        smoke=load(smoke_receipt)
        if (smoke.get('status')!='complete' or smoke.get('scope')!='engineering_only'
                or smoke.get('runtime_signature')!=runtime_signature(runtime)):
            raise ValueError('Smoke receipt does not validate this exact runtime')
        smoke_plan=Path(smoke['plan'])
        if sha(smoke_plan/'manifest.json')!=smoke['manifest_sha256']:
            raise ValueError('Smoke plan identity drift')
        if not load(smoke_plan/'source_bindings.json')['smoke_disjoint_D4']:
            raise ValueError('Smoke is not disjoint')
        if {k:v for k,v in load(smoke_plan/'manifest.json')['files_sha256'].items() if k.startswith('repo/')} != {k:v for k,v in m['files_sha256'].items() if k.startswith('repo/')}:
            raise ValueError('Smoke code differs from production code')
        for name,h in smoke['files_sha256'].items():
            if sha(Path(smoke_receipt).parent/name)!=h:
                raise ValueError('Smoke output receipt drift')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise ValueError('Launch on isolated visible GPU0; CUDA_VISIBLE_DEVICES=0 required')
    out.mkdir(parents=True,exist_ok=True)
    same_or_save(out/'run_binding.json',{'manifest_sha256':expected,'plan':str(plan),
                 'scope':m['scope'],'runtime_signature':runtime_signature(runtime),
                 'smoke_receipt_sha256':sha(smoke_receipt) if smoke_receipt else None})
    # These diagnostics are invoked only after the explicit execution gate.
    version=subprocess.run([runtime['launcher'],'version'],capture_output=True,text=True,check=True)
    if 'Using CUDA backend' not in version.stdout or 'KataGo v1.18.1' not in version.stdout:
        raise ValueError('Wrong engine backend/version')
    inventory=subprocess.run(['nvidia-smi','--id=0','--query-gpu=index,name,uuid,memory.total','--format=csv,noheader'],
                              capture_output=True,text=True,check=True)
    if 'H100' not in inventory.stdout:
        raise ValueError('Registered device family is H100; review a distinct hardware protocol if unavailable')
    save(out/('runtime_observation_'+str(__import__('time').time_ns())+'.json'),{
        'utc':utc(),'version_stdout':version.stdout,'version_stderr':version.stderr,
        'gpu_inventory':inventory.stdout,'affinity':sorted(os.sched_getaffinity(0)),
        'python':sys.version,'runtime_signature':runtime_signature(runtime)})
    refs=lines(plan/'records.jsonl');cohort=lines(plan/'cohort.jsonl');cache=load(plan/'eligible_cache.json')
    namespace=m['runtime_namespace']
    policy=stage(lines(plan/'policy_queries.jsonl'),'policy',out,runtime,namespace)
    reference=stage(lines(plan/'reference_queries.jsonl'),'reference',out,runtime,namespace,cache)
    items,forced_queries=select_actions(cohort,refs,policy,reference)
    # Action-dependent plan is deterministic and durably frozen BEFORE any forced request.
    same_or_save(out/'adjudicated_actions.json',items)
    same_or_save(out/'forced_plan.json',{'rule':'all distinct true-legal selected actions plus reference action',
                 'policy_results_sha256':sha(out/'policy_accepted_results.json'),
                 'reference_results_sha256':sha(out/'reference_accepted_results.json'),
                 'queries':forced_queries,'query_count':len(forced_queries)})
    if len(forced_queries)>m['query_counts']['forced_upper_bound']:
        raise ValueError('Realized forced plan exceeds registered maximum')
    forced=stage(forced_queries,'forced',out,runtime,namespace,cache)
    rows=quality_rows(items,forced)
    report=write_report(out/'analysis',rows,refs,accepted=not engineering)
    if not report['complete_primary']:
        raise ValueError('Incomplete primary evaluator outputs')
    # Verify originals/code/runtime again at final acceptance.
    validate_plan(plan,expected)
    save(out/'complete.json',{'status':'complete','scope':m['scope'],'plan':str(plan),
         'manifest_sha256':expected,'completed_utc':utc(),'runtime_signature':runtime_signature(runtime),
         'positions':len(refs),'policy_queries':len(policy),'reference_queries':len(reference),'forced_queries':len(forced),
         'files_sha256':{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*'))
                        if p.is_file() and p.name!='complete.json' and p.name!='writer.lock'}})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--expected-manifest-sha256',required=True)
    p.add_argument('--smoke-receipt',type=Path)
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    if not a.execute:
        p.error('No inference without explicit --execute and reviewed manifest hash')
    try:
        execute(a.plan.resolve(),a.output_dir.resolve(),a.expected_manifest_sha256,a.smoke_receipt)
    except Exception as exc:
        save(a.output_dir/'halted.json',{'utc':utc(),'error_type':type(exc).__name__,'error':str(exc),
              'status':'halted; preserve all ledgers; unknown dispatches must not be automatically retried'})
        raise
