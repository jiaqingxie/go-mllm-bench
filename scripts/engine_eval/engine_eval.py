#!/usr/bin/env python3
"""Frozen KataGo sensitivity and selected-action evaluation; no new MLLM inference."""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import logging
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent/'vendor/python'), str(ROOT / 'src'), str(ROOT / 'scripts')]
import numpy as np
from sgfmill import sgf, sgf_moves
from go_mllm_bench import protocol_v02, metrics, rules_v02
from report_scoring_v02 import valid_schema

LOG = logging.getLogger('engine-rebuttal')
SEED = 20261112
NETWORK = ROOT / 'artifacts/downloads/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz'
NETWORK_SHA = '9d7a6afed8ff5b74894727e156f04f0cd36060a24824892008fbb6e0cba51f1d'
CPU = ROOT / 'third_party/KataGo-v1.18.1-eigenavx2/squashfs-root/AppRun'
GPU = Path(__file__).parent / 'vendor/cuda12.8/squashfs-root/AppRun'
QUALITY_ARMS = ('B0', '20k:B3:seed42', '20k:B1T:seed42', 'Gemini')

def now():
    return datetime.now(timezone.utc).isoformat()

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False)

def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()

def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

def save(path, x):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(x, indent=2, sort_keys=True, allow_nan=False) + '\n'
    if path.exists() and path.read_text() != data:
        raise ValueError(f'Refusing to replace existing artifact: {path}')
    path.write_text(data)

def save_lines(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    data = ''.join(canonical(row) + '\n' for row in rows)
    if path.exists() and path.read_text() != data:
        raise ValueError(f'Refusing to replace existing artifact: {path}')
    path.write_text(data)

def unique(rows, key='id'):
    out = {}
    for row in rows:
        if row[key] in out:
            raise ValueError(f'Duplicate {key}: {row[key]}')
        out[row[key]] = row
    return out

def phase(record):
    n = record['move_number']
    if not 20 <= n <= 280:
        raise ValueError('Position outside registered phase ranges')
    return 'opening' if n <= 80 else 'middle' if n <= 180 else 'late'

def stratum(record):
    return phase(record) + ':' + record['to_play']

def ordered_strata(records):
    groups = defaultdict(list)
    for r in records:
        groups[stratum(r)].append(r)
    if len(groups) != 6:
        raise ValueError('Expected six phase-by-player cells')
    return {k: sorted(v, key=lambda r: hashlib.sha256(f"{SEED}|{r['game_id']}".encode()).hexdigest())
            for k, v in sorted(groups.items())}

def select(records):
    groups = ordered_strata(records)
    if any(len(v) < 20 for v in groups.values()):
        raise ValueError('Insufficient observations in a registered cell')
    return ([r for v in groups.values() for r in v[:20]],
            [r['position_id'] for v in groups.values() for r in v[:4]])

def history(record):
    game = sgf.Sgf_game.from_bytes(record['clean_sgf'].encode())
    board, moves = sgf_moves.get_setup_and_moves(game)
    if not board.is_empty():
        raise ValueError('Setup stones require a separate registered convention')
    rules_v02.audit_record(record, record['clean_sgf'].encode(), enumerate_moves=False)
    return [[color.upper(), 'pass' if move is None else f'{rules_v02.COLUMNS[move[1]]}{move[0]+1}']
            for color, move in moves]

def query_for(record, visits, forced=None, prefix='unrestricted'):
    q = {'id': f"{prefix}|{record['position_id']}|{visits}" + (f'|{forced}' if forced else ''),
         'moves': history(record), 'rules': 'tromp-taylor', 'komi': float(record['komi']),
         'boardXSize': 19, 'boardYSize': 19, 'maxVisits': visits,
         'includePolicy': False, 'analysisPVLen': 4}
    if forced:
        if forced not in record['legal_moves']:
            raise ValueError('Cannot force an illegal action')
        q['allowMoves'] = [{'player': record['to_play'], 'moves': [forced.lower() if forced == 'PASS' else forced], 'untilDepth': 1}]
    return q

def normalized(row, record, model, source):
    obj = protocol_v02.parse(row.get('response')) if row else None
    valid = valid_schema(obj, 'katago')
    move = metrics.normalize_move(obj.get('best_move')) if obj else None
    return {'position_id': record['position_id'], 'game_id': record['game_id'], 'model': model,
            'source': source, 'returned': bool(row and isinstance(row.get('response'), str) and row['response'].strip()),
            'schema_valid': bool(valid), 'move': move, 'legal': bool(valid and move in record['legal_moves']),
            'response': row.get('response') if row else None,
            'prompt_sha256': row.get('prompt_sha256') if row else None,
            'historical_hit1': bool(valid and move == record['target']['best_move']),
            'historical_hit5': bool(valid and move in record['target']['top_moves'])}

def collect_answers(records):
    base = ROOT / 'artifacts/reports/bench300_20260906_v4'
    adapters = ROOT / 'artifacts/reports/adapted300_seed42_20260907_v1'
    bmeta = json.loads((base / 'report.json').read_text())
    ameta = json.loads((adapters / 'report.json').read_text())
    sources = {}
    for name, upstream in [('B0', 'qwen4'), ('Gemini', 'gemini')]:
        p = base / 'merged_predictions' / upstream / 'katago_image.jsonl'
        expected = bmeta['models'][upstream]['merged_prediction_sha256']['katago:image']
        if sha(p) != expected:
            raise ValueError(f'Accepted baseline snapshot hash mismatch: {name}')
        sources[name] = (p, expected)
    for name, entry in ameta['models'].items():
        if name == 'B0':
            continue
        p = adapters / 'sources' / name.replace(':', '_') / 'predictions.jsonl'
        expected = entry['source_sha256']['predictions.jsonl']
        if sha(p) != expected:
            raise ValueError(f'Accepted adapter snapshot hash mismatch: {name}')
        sources[name] = (p, expected)
    allrows, audit = [], {}
    ids = {r['position_id'] for r in records}
    for name, (p, expected) in sources.items():
        rows = [r for r in read_jsonl(p) if r['task'] == 'katago' and r['modality'] == 'image']
        by_id = unique(rows, 'position_id')
        if set(by_id) - ids:
            raise ValueError(f'Unknown prediction IDs in {name}')
        out = [normalized(by_id.get(r['position_id']), r, name, str(p.relative_to(ROOT))) for r in records]
        allrows.extend(out)
        audit[name] = {'path': str(p.relative_to(ROOT)), 'sha256': expected, 'rows': len(rows),
                       **{k: sum(int(r[k]) for r in out) for k in ['returned', 'schema_valid', 'legal', 'historical_hit1', 'historical_hit5']}}
        refmetrics = bmeta['models'][{'B0':'qwen4','Gemini':'gemini'}[name]]['metrics']['katago:image'] if name in ['B0','Gemini'] else ameta['models'][name]['metrics']['katago:image']
        if not np.isclose(audit[name]['historical_hit5'] / 300, refmetrics['teacher_top5_hit']):
            raise ValueError(f'Historical Hit@5 does not reproduce accepted report: {name}')
    return allrows, audit

def prepare(out):
    records_path = ROOT / 'artifacts/go_mllm_bench_v1/records.jsonl'
    records = read_jsonl(records_path)
    if sha(records_path) != 'd685cda31ae427b6aa5c56b31bee336fa57bd9cf9c7f794c99674d5e78c3437f':
        raise ValueError('Frozen benchmark hash mismatch')
    if len(records) != 300 or len({r['game_id'] for r in records}) != 300:
        raise ValueError('Expected 300 distinct source games')
    if sha(NETWORK) != NETWORK_SHA or any(r['teacher']['model_sha256'] != NETWORK_SHA for r in records):
        raise ValueError('Teacher network mismatch')
    subset, nested = select(records)
    # Freeze membership before loading any predictions or new labels.
    save_lines(out / 'records120.jsonl', subset)
    save(out / 'subset24_ids.json', nested)
    allanswers, audit = collect_answers(records)
    subsetids = {r['position_id'] for r in subset}
    answers = [r for r in allanswers if r['position_id'] in subsetids]
    save_lines(out / 'answers120.jsonl', answers)
    save(out / 'answer_audit300.json', audit)
    queries = [query_for(r, v) for r in subset for v in ([64, 4096, 1024, 16384] if r['position_id'] in nested else [64, 4096])]
    save_lines(out / 'unrestricted_queries.jsonl', queries)
    diagnostics = read_jsonl(ROOT / 'artifacts/diagnostic_dev12_20260906/records.jsonl')
    if {r['game_id'] for r in diagnostics} & {r['game_id'] for r in records}:
        raise ValueError('Diagnostic source-game overlap')
    save_lines(out / 'diagnostics.jsonl', diagnostics[:2])
    dependencies = ['src/go_mllm_bench/protocol_v02.py', 'src/go_mllm_bench/metrics.py', 'src/go_mllm_bench/rules_v02.py',
                    'src/go_mllm_bench/utils.py', 'scripts/report_scoring_v02.py']
    manifest = {'protocol':'rebuttal-engine-v1', 'seed': SEED, 'records_sha256': sha(records_path),
                'selection':'First20 per phase×side after sha256(20261112|game_id); first4 nested; no answer/label selection',
                'positions':120, 'nested_positions':24, 'strata':dict(Counter(stratum(r) for r in subset)),
                'network':str(NETWORK.relative_to(ROOT)), 'network_sha256':NETWORK_SHA,
                'historical_teacher':{'visits':64, 'original_config_available':False, 'original_binary_verified':False,
                 'scope':'Historical64 versus fresh4096 is combined teacher sensitivity; fresh64 versus fresh4096 holds our configuration fixed.',
                 'evidence':'configs/benchmark_300_plan.json pending_label_gates and submission appendix'},
                'unrestricted_visits':[64,4096], 'nested_extra_visits':[1024,16384], 'forced_visits':4096,
                'quality_arms':list(QUALITY_ARMS), 'quality_reference':'Unrestricted4096 order=0, re-evaluated at forced4096',
                'denominator':'All120 for binary outcomes; valid/legal coverage alongside conditional quality',
                'quality_names':['signed mover win-probability gap (percentage points)', 'signed mover score gap (points)'],
                'acceptable_move_threshold_points':2.0, 'bootstrap':{'replicates':10000,'seed':SEED,'unit':'source game','stratified':True},
                'files':{name:sha(out/name) for name in ['records120.jsonl','subset24_ids.json','answers120.jsonl','answer_audit300.json','unrestricted_queries.jsonl','diagnostics.jsonl']},
                'read_only_dependencies':{p:sha(ROOT/p) for p in dependencies},
                'unrestricted_query_count':len(queries), 'unrestricted_visit_budget':sum(q['maxVisits'] for q in queries)}
    save(out / 'manifest.json', manifest)
    LOG.info('Frozen120 positions;24 nested; %d unrestricted queries; %d answers',len(queries),len(answers))
    return manifest

def check_frozen(data):
    m = json.loads((data / 'manifest.json').read_text())
    for p, h in m['files'].items():
        if sha(data/p) != h: raise ValueError(f'Frozen input changed: {p}')
    for p, h in m['read_only_dependencies'].items():
        if sha(ROOT/p) != h: raise ValueError(f'Shared read-only dependency changed: {p}')
    if sha(NETWORK) != m['network_sha256']: raise ValueError('Network changed')
    return m

def config_text(backend, concurrency, eigen_threads):
    # Search semantics match across budgets. Backend/concurrency differences are disclosed.
    return '\n'.join([
        'logToStderr = true', 'warnUnusedFields = true', 'reportAnalysisWinratesAs = BLACK',
        f'numAnalysisThreads = {concurrency}', 'numSearchThreads = 1',
        f'nnMaxBatchSize = {max(1, concurrency)}',
        'nnCacheSizePowerOfTwo = 20', 'nnMutexPoolSizePowerOfTwo = 14', 'maxVisits = 4096',
        'nnRandomize = false', 'nnRandSeed = go-mllm-rebuttal-20261112',
        # v1.18.1 analysis.cpp initializes its own search RNG; searchRandSeed is a GTP-only unused key here.
        'rootNumSymmetriesToSample = 1',
        'rootSymmetryPruning = false', 'wideRootNoise = 0', 'ignorePreRootHistory = false',
        'chosenMoveTemperature = 0', 'chosenMoveTemperatureEarly = 0',
        'searchFactorAfterOnePass = 1', 'searchFactorAfterTwoPass = 1',
        'analysisPVLen = 4', 'playoutDoublingAdvantage = 0',
    ] + (['cudaDeviceToUse = 0'] if backend == 'gpu' else [f'numEigenThreadsPerModel = {eigen_threads}'])) + '\n'

def verify_result(q, result):
    if result.get('id') != q['id'] or result.get('isDuringSearch') is not False:
        raise ValueError('Final query/result identity mismatch')
    if result.get('turnNumber') != len(q['moves']):
        raise ValueError('Final result turn mismatch')
    info = result.get('moveInfos', [])
    if not info or not any(m.get('order') == 0 for m in info):
        raise ValueError('No ranked root action')
    rv = result['rootInfo']['visits']
    if rv != q['maxVisits']:
        raise ValueError(f'Visit-budget mismatch: requested{q["maxVisits"]}, observed{rv}')
    expected_player = 'W' if q['moves'] and q['moves'][-1][0] == 'B' else 'B'
    if result['rootInfo']['currentPlayer'] != expected_player:
        raise ValueError('Wrong player at analyzed root')
    for row in info:
        if not np.isfinite(row['winrate']) or not 0 <= row['winrate'] <= 1 or not np.isfinite(row['scoreLead']):
            raise ValueError('Nonfinite or out-of-range engine value')
    if 'allowMoves' in q:
        expected = metrics.normalize_move(q['allowMoves'][0]['moves'][0])
        found = [m for m in info if metrics.normalize_move(m['move']) == expected and m['visits'] > 0]
        if len(found) != 1 or any(metrics.normalize_move(m['move']) != expected and m['visits'] > 0 for m in info):
            raise ValueError('Root restriction was not obeyed')

def completed_results(queries, raw, require_complete=True):
    expected = unique(queries); finals = {}
    for result in raw:
        if 'error' in result:
            raise ValueError(f'Engine query error: {result}')
        if 'warning' in result:
            raise ValueError(f'Engine warning requires audit: {result}')
        if result.get('isDuringSearch') is not False:
            raise ValueError('Unexpected nonfinal response')
        qid = result.get('id')
        if qid not in expected or qid in finals:
            raise ValueError('Unknown or duplicate final response')
        verify_result(expected[qid], result); finals[qid] = result
    if require_complete and set(finals) != set(expected):
        raise ValueError(f'Incomplete query/results join: {len(finals)}/{len(expected)}')
    return finals

def run_queries(queries, out, backend='cpu', concurrency=1, eigen_threads=4, timeout=3600):
    out.mkdir(parents=True, exist_ok=True)
    save_lines(out/'queries.jsonl', queries)
    cfg = out/'analysis.cfg'; text = config_text(backend, concurrency, eigen_threads)
    if cfg.exists() and cfg.read_text() != text: raise ValueError('Resume config differs')
    cfg.write_text(text)
    launcher = CPU if backend == 'cpu' else GPU
    binary = launcher.parent/'usr/bin/katago'
    env = os.environ.copy()
    if backend == 'gpu': env['CUDA_VISIBLE_DEVICES'] = '0'
    version = subprocess.run([str(launcher),'version'],capture_output=True,text=True,check=True,env=env)
    if (backend=='gpu' and 'CUDA' not in version.stdout) or (backend=='cpu' and 'Eigen' not in version.stdout):
        raise ValueError('Selected binary does not match requested compute backend')
    gpu_info=None
    if backend=='gpu':
        gpu_info=subprocess.run(['nvidia-smi','--query-gpu=index,name,uuid','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout
    snapshot=out/'runner_snapshot.py'
    if snapshot.exists() and sha(snapshot)!=sha(__file__):raise ValueError('Runner snapshot changed')
    snapshot.write_bytes(Path(__file__).read_bytes())
    vendor_manifest = Path(__file__).parent / 'vendor/python/DEPENDENCIES.json'
    fingerprint = {'binary_sha256':sha(binary), 'launcher_sha256':sha(launcher), 'network_sha256':sha(NETWORK),
                   'config_sha256':sha(cfg), 'queries_sha256':sha(out/'queries.jsonl'), 'backend':backend,
                   'version_stdout':version.stdout, 'version_stderr':version.stderr,
                   'code_sha256':sha(__file__), 'cpu_affinity':sorted(os.sched_getaffinity(0)),
                   'CUDA_VISIBLE_DEVICES':env.get('CUDA_VISIBLE_DEVICES'),
                   'gpu_inventory':gpu_info,'python_version':sys.version,'numpy_version':np.__version__,
                   'vendored_sgfmill_manifest_sha256':sha(vendor_manifest) if vendor_manifest.is_file() else None,
                   'search_randomness':'v1.18.1 analysis engine internally seeds search; nnRandomize=false, but bitwise rerun equivalence is not claimed.'}
    if not vendor_manifest.is_file():
        fingerprint['sgfmill_sha256'] = {p.name: sha(p) for p in sorted(Path(sgf.__file__).parent.glob('*.py'))}
    save(out/'fingerprint.json',fingerprint)
    rawpath = out/'raw_responses.jsonl'
    existing = read_jsonl(rawpath) if rawpath.exists() else []
    finals = completed_results(queries, existing, require_complete=False)
    todo = [q for q in queries if q['id'] not in finals]
    if not todo:
        return completed_results(queries,existing)
    runid = str(time.time_ns()); start = time.monotonic(); messages = queue.Queue()
    command = [str(launcher),'analysis','-config',str(cfg.resolve()),'-model',str(NETWORK)]
    save(out/f'session_{runid}.json',{'started_utc':now(),'command':command,'remaining_queries':len(todo)})
    with (out/f'stderr_{runid}.log').open('w') as err, rawpath.open('a') as rawfile, (out/'timing.jsonl').open('a') as timing:
        p = subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,bufsize=1,env=env,cwd=out)
        def reader():
            try:
                for line in p.stdout:
                    messages.put(line)
            finally:
                messages.put(None)
        thread = threading.Thread(target=reader,daemon=True);thread.start()
        pending = {}; sent = 0; total = len(todo)
        try:
            while sent < total or pending:
                while sent < total and len(pending) < concurrency:
                    q = todo[sent];p.stdin.write(canonical(q)+'\n');p.stdin.flush()
                    pending[q['id']] = (q,time.monotonic());sent += 1
                left = timeout - max(time.monotonic()-t for _,t in pending.values())
                if left <= 0: raise TimeoutError('Engine query exceeded registered timeout')
                try:
                    line = messages.get(timeout=min(left,60))
                except queue.Empty:
                    LOG.info('Waiting on %d queries, oldest %.1fs',len(pending),timeout-left)
                    continue
                if line is None: raise RuntimeError(f'Engine exited prematurely: {p.poll()}')
                result = json.loads(line);rawfile.write(canonical(result)+'\n');rawfile.flush()
                if 'error' in result or 'warning' in result: raise ValueError(f'Engine rejected/warned on query: {result}')
                qid = result.get('id')
                if qid not in pending: raise ValueError(f'Unknown/duplicate response {qid}')
                q,t = pending.pop(qid);verify_result(q,result);finals[qid]=result
                timing.write(canonical({'id':qid,'finished_utc':now(),'seconds':time.monotonic()-t,'visits':result['rootInfo']['visits'],'session':runid})+'\n');timing.flush()
                LOG.info('%s %d/%d done (%d cumulative), %.1fs',out.name,len(finals)-(len(queries)-total),total,len(finals),time.monotonic()-start)
            p.stdin.close();p.wait(timeout=30);thread.join(timeout=5)
            if p.returncode: raise RuntimeError(f'Engine nonzero exit{p.returncode}')
            while not messages.empty():
                extra=messages.get_nowait()
                if extra is not None:
                    rawfile.write(extra);rawfile.flush()
                    raise ValueError('Unexpected extra engine output after all query results')
        finally:
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=10)
                except subprocess.TimeoutExpired:p.kill();p.wait()
    joined = completed_results(queries,read_jsonl(rawpath))
    stderr_text='\n'.join(p.read_text() for p in out.glob('stderr_*.log'))
    if 'Unused key' in stderr_text or 'WARNING:' in stderr_text:
        raise ValueError('Engine stderr warning requires audit before accepting this stage')
    save(out/'complete.json',{'status':'complete','queries':len(queries),'queries_sha256':sha(out/'queries.jsonl'),
                            'raw_responses_sha256':sha(rawpath),'fingerprint_sha256':sha(out/'fingerprint.json')})
    return joined

def reference_move(result):
    return metrics.normalize_move(next(m['move'] for m in result['moveInfos'] if m['order']==0))

def forced_queries(records, answers, unrestricted):
    by_position = defaultdict(set)
    for a in answers:
        if a['model'] in QUALITY_ARMS and a['legal']:
            by_position[a['position_id']].add(a['move'])
    queries=[]
    for r in records:
        ref = reference_move(unrestricted[f"unrestricted|{r['position_id']}|4096"])
        by_position[r['position_id']].add(ref)
        for move in sorted(by_position[r['position_id']]):
            queries.append(query_for(r,4096,move,'forced'))
    return queries

def mover_gaps(reference, selected, player):
    sign = 1 if player == 'B' else -1 if player == 'W' else None
    if sign is None: raise ValueError('Unknown player')
    return (100*sign*(reference['winrate']-selected['winrate']), sign*(reference['scoreLead']-selected['scoreLead']))

def forced_info(result, move):
    return next(m for m in result['moveInfos'] if metrics.normalize_move(m['move'])==move and m['visits']>0)

def bootstrap_indices(records, count=10000):
    rng=np.random.default_rng(SEED);groups=defaultdict(list)
    for i,r in enumerate(records):groups[stratum(r)].append(i)
    return np.concatenate([rng.choice(v,size=(count,len(v)),replace=True) for _,v in sorted(groups.items())],axis=1)

def estimate(values, indices):
    a=np.asarray(values,dtype=float);valid=np.isfinite(a)
    if not valid.any():return {'n':0,'mean':None,'bootstrap95':None}
    s=a[indices];n=np.isfinite(s).sum(axis=1);ok=n>0
    means=np.nansum(s,axis=1)[ok]/n[ok]
    return {'n':int(valid.sum()),'mean':float(a[valid].mean()),'bootstrap95':np.quantile(means,[.025,.975]).tolist()}

def report(data, out):
    manifest=check_frozen(data);records=read_jsonl(data/'records120.jsonl');answers=read_jsonl(data/'answers120.jsonl')
    queries=read_jsonl(data/'unrestricted_queries.jsonl')
    un=completed_results(queries,read_jsonl(out/'unrestricted/raw_responses.jsonl'))
    fq=forced_queries(records,answers,un)
    if digest(fq)!=digest(read_jsonl(out/'forced/queries.jsonl')):raise ValueError('Forced plan differs from frozen answers/reference')
    forced=completed_results(fq,read_jsonl(out/'forced/raw_responses.jsonl'))
    indices=bootstrap_indices(records);models=sorted({a['model'] for a in answers});answermap={(a['model'],a['position_id']):a for a in answers}
    vectors={};summaries={};pergame=[]
    for model in models:
        v=defaultdict(list)
        for r in records:
            pid=r['position_id'];a=answermap[model,pid];row={'model':model,'position_id':pid,'game_id':r['game_id'],'stratum':stratum(r)}
            for key in ['returned','schema_valid','legal','historical_hit1','historical_hit5']:row[key]=int(a[key])
            for visits in [64,4096]:
                candidates=sorted(un[f'unrestricted|{pid}|{visits}']['moveInfos'],key=lambda m:m['order'])[:5]
                moves=[metrics.normalize_move(m['move']) for m in candidates]
                row[f'fresh{visits}_hit1']=int(a['schema_valid'] and a['move']==moves[0])
                row[f'fresh{visits}_hit5']=int(a['schema_valid'] and a['move'] in moves)
            if model in QUALITY_ARMS:
                row.update(win_gap_pp=None,score_gap_points=None,acceptable_le2_points=0)
                if a['legal']:
                    rm=reference_move(un[f'unrestricted|{pid}|4096'])
                    ref=forced_info(forced[f'forced|{pid}|4096|{rm}'],rm)
                    action=forced_info(forced[f"forced|{pid}|4096|{a['move']}"],a['move'])
                    dw,ds=mover_gaps(ref,action,r['to_play']);row.update(win_gap_pp=dw,score_gap_points=ds,acceptable_le2_points=int(ds<=2))
            for k,val in row.items():
                if k not in ['model','position_id','game_id','stratum']:v[k].append(np.nan if val is None else val)
            pergame.append(row)
        vectors[model]=v;summaries[model]={k:estimate(a,indices) for k,a in v.items()}
        if model in QUALITY_ARMS:
            for key in ['win_gap_pp','score_gap_points']:
                a=np.asarray(v[key]);a=a[np.isfinite(a)]
                summaries[model][key].update(median=float(np.median(a)) if len(a) else None,quantiles=np.quantile(a,[.1,.5,.9]).tolist() if len(a) else None,negative_fraction=float((a<0).mean()) if len(a) else None)
    contrasts={}
    for left,right in itertools.combinations(models,2):
        contrasts[left+' minus '+right]={k:estimate(np.array(vectors[left][k])-np.array(vectors[right][k]),indices) for k in vectors[left] if k in vectors[right]}
    teacher=[]
    for r in records:
        pid=r['position_id'];old=r['target']['top_moves'];low=un[f'unrestricted|{pid}|64'];high=un[f'unrestricted|{pid}|4096']
        lists={str(v):[metrics.normalize_move(m['move']) for m in sorted(un[f'unrestricted|{pid}|{v}']['moveInfos'],key=lambda x:x['order'])[:5]] for v in [64,4096]}
        teacher.append({'position_id':pid,'game_id':r['game_id'],'historical64_best':r['target']['best_move'],'historical64_list':old,'fresh_lists':lists,
                        'historical64_vs4096_best_equal':int(r['target']['best_move']==lists['4096'][0]),
                        'historical64_vsfresh64_best_equal':int(r['target']['best_move']==lists['64'][0]),
                        'fresh64_vs4096_best_equal':int(lists['64'][0]==lists['4096'][0]),
                        'historical64_vs4096_jaccard':len(set(old)&set(lists['4096']))/len(set(old)|set(lists['4096'])),
                        'historical64_vsfresh64_jaccard':len(set(old)&set(lists['64']))/len(set(old)|set(lists['64'])),
                        'fresh64_vs4096_jaccard':len(set(lists['64'])&set(lists['4096']))/len(set(lists['64'])|set(lists['4096'])),
                        'uniform_legal_hit5_historical64':len(set(old)&set(r['legal_moves']))/len(r['legal_moves']),
                        'uniform_legal_hit5_fresh4096':len(set(lists['4096'])&set(r['legal_moves']))/len(r['legal_moves'])})
    changes={model:{f'fresh4096_minus_{base}_{metric}':estimate(np.array(vectors[model][f'fresh4096_{metric}'])-np.array(vectors[model][f'{base}_{metric}']),indices)
                    for base in ['historical','fresh64'] for metric in ['hit1','hit5']} for model in models}
    # Historical fields have no explicit64 suffix because they are immutable archived labels.
    ladder=[];nested=set(json.loads((data/'subset24_ids.json').read_text()))
    for r in records:
        if r['position_id'] in nested:
            pid=r['position_id'];lists={str(v):[metrics.normalize_move(m['move']) for m in sorted(un[f'unrestricted|{pid}|{v}']['moveInfos'],key=lambda x:x['order'])[:5]] for v in [64,1024,4096,16384]}
            ladder.append({'position_id':pid,'game_id':r['game_id'],'lists':lists,'hit_by_model':{m:{v:{'hit1':int(answermap[m,pid]['schema_valid'] and answermap[m,pid]['move']==moves[0]),'hit5':int(answermap[m,pid]['schema_valid'] and answermap[m,pid]['move'] in moves)} for v,moves in lists.items()} for m in models}})
    nested_records=[r for r in records if r['position_id'] in nested];nested_indices=bootstrap_indices(nested_records)
    ladder_summary={m:{v:{metric:estimate([r['hit_by_model'][m][v][metric] for r in ladder],nested_indices)
                         for metric in ['hit1','hit5']} for v in ['64','1024','4096','16384']} for m in models}
    ladder_changes={m:{metric:estimate([r['hit_by_model'][m]['16384'][metric]-r['hit_by_model'][m]['4096'][metric] for r in ladder],nested_indices)
                       for metric in ['hit1','hit5']} for m in models}
    result={'status':'complete','positions':120,'models':summaries,'paired_model_contrasts':contrasts,'paired_teacher_changes':changes,
            'rankings':{k:sorted([{'model':m,'mean':summaries[m][k]['mean']} for m in models],key=lambda x:(-x['mean'],x['model'])) for k in ['historical_hit1','historical_hit5','fresh64_hit1','fresh64_hit5','fresh4096_hit1','fresh4096_hit5']},
            'teacher_stability':{k:estimate([r[k] for r in teacher],indices) for k in teacher[0] if k not in ['position_id','game_id','historical64_best','historical64_list','fresh_lists']},
            'shortlist_lengths':{'historical64':dict(Counter(len(r['historical64_list']) for r in teacher)),**{f'fresh{v}':dict(Counter(len(r['fresh_lists'][str(v)]) for r in teacher)) for v in [64,4096]}},
            'nested_ladder':ladder,'nested_ladder_summary':ladder_summary,'nested_16384_minus4096':ladder_changes,
            'manifest_sha256':sha(data/'manifest.json'),'historical_teacher':manifest['historical_teacher'],
            'qualification':'Finite-search signed reference gaps, not exact optimal-action regret; invalid answers remain binary failures; conditional gaps show legal coverage. Descriptive paired game bootstrap, not seed variance or multiplicity-adjusted inference.',
            'provenance':{s:{'fingerprint':json.loads((out/s/'fingerprint.json').read_text()),'raw_sha256':sha(out/s/'raw_responses.jsonl')} for s in ['unrestricted','forced']}}
    save_lines(out/'per_game.jsonl',pergame);save_lines(out/'teacher_stability.jsonl',teacher);save(out/'report.json',result)
    LOG.info('Report complete: %s',out/'report.json')
    return result

def smoke(data,out,backend,concurrency,eigen_threads):
    check_frozen(data);records=read_jsonl(data/'diagnostics.jsonl')
    queries=[query_for(r,v,prefix='smoke') for r in records for v in ([16,64,1024] if backend=='gpu' else [16,64])]
    start=time.monotonic();results=run_queries(queries,out/'unrestricted',backend,concurrency,eigen_threads)
    forced=[]
    for r in records:
        low=results[f"smoke|{r['position_id']}|16"]
        seen={metrics.normalize_move(m['move']) for m in low['moveInfos']}
        absent=next(m for m in r['legal_moves'] if m not in seen and m!='PASS')
        forced.extend([query_for(r,64,absent,'smoke_forced'),query_for(r,64,reference_move(low),'smoke_forced')])
    forcedresults=run_queries(forced,out/'forced',backend,concurrency,eigen_threads)
    elapsed=time.monotonic()-start;visits=sum(q['maxVisits'] for q in queries+forced)
    timing=read_jsonl(out/'unrestricted/timing.jsonl')+read_jsonl(out/'forced/timing.jsonl')
    result={'status':'passed','backend':backend,'source_games':[r['game_id'] for r in records],
            'disjoint_from_frozen300':True,'queries':len(queries)+len(forced),'requested_visits':visits,
            'wall_seconds_including_two_engine_starts':elapsed,'end_to_end_visits_per_second':visits/elapsed,
            'aggregate_query_seconds':sum(t['seconds'] for t in timing),
            'forced_actions_including_omitted_candidates':[q['allowMoves'][0] for q in forced],
            'upper_bound_production_seconds_at_smoke_rate':3374592/(visits/elapsed),
            'limitations':'Low-visit startup-inclusive smoke; production concurrency and long-search efficiency require GPU measurement.'}
    save(out/'smoke_summary.json',result);LOG.info('Smoke passed: %.2f visits/s, %.1fs',visits/elapsed,elapsed)

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','smoke','run','report']);p.add_argument('--data-dir',type=Path,default=ROOT/'artifacts/rebuttal_20261112/engine/frozen');p.add_argument('--checkpoint-dir',type=Path,default=NETWORK.parent);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--backend',choices=['cpu','gpu'],default='cpu');p.add_argument('--concurrency',type=int,default=1);p.add_argument('--eigen-threads',type=int,default=4);p.add_argument('--cpus',type=str);args=p.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)sZ | %(levelname)s | %(message)s')
    if args.cpus:
        cpus={int(v) for v in args.cpus.split(',')}
        if not cpus<=os.sched_getaffinity(0):raise ValueError('Requested CPU affinity is outside allowed cores')
        os.sched_setaffinity(0,cpus)
    if not 1<=args.concurrency<=64 or args.eigen_threads<1:raise ValueError('Invalid concurrency')
    if args.mode=='prepare':prepare(args.output_dir);return
    check_frozen(args.data_dir)
    if args.mode=='smoke':smoke(args.data_dir,args.output_dir,args.backend,args.concurrency,args.eigen_threads);return
    if args.mode=='report':report(args.data_dir,args.output_dir);return
    records=read_jsonl(args.data_dir/'records120.jsonl');answers=read_jsonl(args.data_dir/'answers120.jsonl')
    results=run_queries(read_jsonl(args.data_dir/'unrestricted_queries.jsonl'),args.output_dir/'unrestricted',args.backend,args.concurrency,args.eigen_threads)
    forced=forced_queries(records,answers,results)
    save(args.output_dir/'forced_plan.json',{'queries':len(forced),'visits':sum(q['maxVisits'] for q in forced),'quality_arms':list(QUALITY_ARMS),'unrestricted_results_sha256':sha(args.output_dir/'unrestricted/raw_responses.jsonl')})
    run_queries(forced,args.output_dir/'forced',args.backend,args.concurrency,args.eigen_threads)
    report(args.data_dir,args.output_dir)

if __name__=='__main__':main()
