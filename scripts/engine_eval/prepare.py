#!/usr/bin/env python3
"""Offline input/code freeze. This module never launches KataGo."""
import argparse
from collections import Counter
from pathlib import Path
import shutil
import sys

from common import REPO, code_hashes, digest, lines, load, project_root, save, sha, verify_files, write_lines
from setup import coord, initial_stones, validate_setup
from study import ARMS, create_cohort, eligible_cache, reference_query, true_state
from sgfmill import sgf, sgf_moves
from go_mllm_bench import rules_v02


def d4(board):
    cells = {}
    for k in range(8):
        dst = [['.']*19 for _ in range(19)]
        for r in range(19):
            for c in range(19):
                rr, cc = r, 18-c if k >= 4 else c
                for _ in range(k % 4):
                    rr, cc = cc, 18-rr
                dst[rr][cc] = board[r][c]
        cells[digest([''.join(row) for row in dst])] = True
    return set(cells)


def smoke_refs():
    # Predetermined 2/3-ply engineering positions, independent of study outcomes.
    texts = ['(;GM[1]FF[4]SZ[19]KM[7.5]RU[tromp-taylor];B[bc];W[po])',
             '(;GM[1]FF[4]SZ[19]KM[7.5]RU[tromp-taylor];B[mn];W[dd];B[ra])']
    refs = []
    for i, text in enumerate(texts):
        g = sgf.Sgf_game.from_string(text)
        board, moves = sgf_moves.get_setup_and_moves(g)
        history = {rules_v02.key(board)}
        for color, move in moves:
            board.play(*move, color)
            history.add(rules_v02.key(board))
        side = 'B' if len(moves) % 2 == 0 else 'W'
        legal, repetition = rules_v02.moves_for_board(board, side, history)
        refs.append({'position_id': 'engineering-synthetic-'+str(i), 'game_id': 'engineering-synthetic-'+str(i),
            'board': rules_v02.board_rows(board), 'to_play': side, 'rules': 'tromp-taylor', 'komi': 7.5,
            'move_number': len(moves), 'clean_sgf': text, 'legal_moves': legal, 'superko_forbidden_moves': repetition})
    return refs


def prepare(out, design, smoke=False):
    root = project_root()
    out = Path(out).resolve()
    if out.exists():
        raise ValueError('Freeze destination must be new')
    protocol = load(design/'protocol.json')
    if protocol['status'] != 'design_frozen_before_any_new_policy_query; implementation and execution separately assigned':
        raise ValueError('Finalized design required')
    verify_files(design, protocol['design_files_sha256'])
    source_hashes = load(design/'source_hashes.json')
    verify_files(root, source_hashes)
    gateway = root/'artifacts/rebuttal_20261112/gateway_offline/plan_v2'
    gm = load(gateway/'manifest.json')
    for name in ('static_records.jsonl', 'static_request_plan.jsonl', 'source_manifest.json'):
        if sha(gateway/name) != gm['files_sha256'][name]:
            raise ValueError('Gateway input lock drift')
    for path, h in load(gateway/'source_manifest.json')['inputs'].items():
        if sha(path) != h:
            raise ValueError('Gateway source drift')
    for field, binding in protocol['runtime'].items():
        if isinstance(binding, dict) and 'path' in binding and sha(root/binding['path']) != binding['sha256']:
            raise ValueError('Runtime drift: '+field)
    source_refs = lines(gateway/'static_records.jsonl')
    refs = smoke_refs() if smoke else source_refs
    if not smoke and (len(refs) != 300 or len({r['game_id'] for r in refs}) != 300):
        raise ValueError('Original300 distinct games required')
    upstream = lines(gateway/'static_request_plan.jsonl')
    if smoke:
        forbidden = set().union(*(d4(r['board']) for r in source_refs + lines(gateway/'play_records.jsonl')))
        if any(d4(r['board']) & forbidden for r in refs):
            raise ValueError('Engineering state overlaps study input under D4')
        upstream = [{'position_id': r['position_id'], 'game_id': r['game_id'], 'state': a,
            'request_id': 'engineering:'+r['position_id']+':'+a,
            'upstream_raw_response': None if a == 'oracle' else __import__('json').dumps({'board': r['board']}),
            'upstream_valid': True, 'upstream_exact': True} for r in refs for a in ARMS]
    for i, ref in enumerate(refs):
        true_state(ref)
        if i % 50 == 0:
            print('audited authentic histories', i, '/', len(refs), flush=True)
    cohort, queries = create_cohort(upstream, refs)
    if not smoke:
        proposed = lines(design/'proposed_policy_queries.jsonl')
        if queries != proposed:
            raise ValueError('Independent policy query freeze differs from design')
        if len(queries) != 463 or len(cohort) != 900:
            raise ValueError('Unexpected full cohort cardinality')
    out.mkdir(parents=True)
    shutil.copytree(REPO, out/'repo', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copy2(design/'protocol.json', out/'protocol.json')
    shutil.copy2(design/'DESIGN.md', out/'DESIGN.md')
    shutil.copy2(design/'analysis.cfg', out/'analysis.cfg')
    launcher = root/protocol['runtime']['binary']['path']
    launcher = launcher.parents[2]/'AppRun'
    runtime = {field: str(root/protocol['runtime'][field]['path']) for field in ('binary','network')}
    runtime.update(config=str(out/'analysis.cfg'), launcher=str(launcher), backend='CUDA12.8', concurrency=8,
                   device='visible index0', search_randomness='Internal search RNG; bitwise rerun equivalence not claimed')
    for field in ('binary','network','config','launcher'):
        runtime[field+'_sha256'] = sha(runtime[field])
    runtime['bundled_library_sha256'] = {str(p):sha(p) for p in sorted((launcher.parent/'usr/lib').glob('*')) if p.is_file()}
    candidates = {} if smoke else eligible_cache(protocol, runtime)
    # The older runner's complete fingerprint includes a different runner code,
    # process/affinity and GPU provenance. Matching only engine/config hashes is
    # insufficient for the stricter parent requirement. Freeze fresh queries.
    cache = {}
    reference_queries = [reference_query(r) for r in refs]
    write_lines(out/'records.jsonl', refs)
    write_lines(out/'upstream_locks.jsonl', upstream)
    write_lines(out/'cohort.jsonl', cohort)
    write_lines(out/'policy_queries.jsonl', queries)
    write_lines(out/'reference_queries.jsonl', reference_queries)
    save(out/'eligible_cache.json', cache)
    save(out/'cache_audit.json', {'accepted_cached_results':0,
         'semantic_4096_candidates_with_pinned_source_receipts':len(candidates),
         'decision':'fresh queries; entire old versus new execution fingerprint is not identical',
         'candidate_source_bindings':protocol['cache_policy']['allowed_source_files_sha256'] if not smoke else {},
         'no_candidate_quality_selection':True})
    save(out/'runtime.json', runtime)
    save(out/'source_bindings.json', {'protocol_sha256':sha(design/'protocol.json'), 'design':str(design),
         'design_files_sha256':protocol['design_files_sha256'], 'source_files_sha256':source_hashes,
         'gateway_manifest_sha256':sha(gateway/'manifest.json'), 'smoke_disjoint_D4':bool(smoke)})
    expected_forced_max = len(queries)+len(refs)
    manifest = {'status':'FROZEN_OFFLINE_AWAITING_ROOT_REVIEW_AND_DISJOINT_SMOKE',
        'scope':'engineering_only' if smoke else 'additional_specialist_policy_control',
        'protocol_sha256':sha(out/'protocol.json'), 'positions':len(refs), 'cohort_rows':len(cohort),
        'arms':list(ARMS), 'setup_counts':{a:dict(Counter(r['status'] for r in cohort if r['state']==a)) for a in ARMS},
        'query_counts':{'policy':len(queries),'reference':len(reference_queries),'forced_upper_bound':expected_forced_max,
                        'eligible_cached_reference':sum(digest({k:v for k,v in q.items() if k!='id'}) in cache for q in reference_queries)},
        'maximum_visits_without_cache':4096*(len(queries)+len(refs)+expected_forced_max),
        'runtime_namespace':digest(runtime), 'runtime':runtime,
        'files_sha256':{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()},
        'actual_engine_calls':0, 'execution_requires':'Explicit --execute plus exact reviewed manifest SHA; production additionally requires accepted disjoint smoke receipt'}
    save(out/'manifest.json',manifest)
    print('freeze',out,'sha256',sha(out/'manifest.json'),flush=True)
    return manifest


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-dir',required=True,type=Path)
    parser.add_argument('--design-dir',type=Path,default=project_root()/'runs/experiments/rebuttal_engine_state_policy_design')
    parser.add_argument('--smoke',action='store_true')
    a=parser.parse_args()
    prepare(a.output_dir,a.design_dir,a.smoke)
