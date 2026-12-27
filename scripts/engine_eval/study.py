"""Frozen occupancy policy and separate authentic-history adjudication/evaluation."""
from collections import defaultdict
from pathlib import Path
import math

from common import digest, load, lines, project_root, sha, verify_files
from setup import action, initial_stones, parse_board, validate_setup
from transport import ranked, verify_result
from experiments.agent_environment import GoEnvironment
from go_mllm_bench import rules_v02
from sgfmill import boards, sgf, sgf_moves

ARMS = ('oracle', 'B2', 'B3')


def payload(q):
    return {k: v for k, v in q.items() if k != 'id'}


def identified(body, stage):
    return {'id': stage + '|' + digest(body), **body}


def policy_query(board, ref):
    return identified({'initialStones': initial_stones(board), 'moves': [],
        'initialPlayer': ref['to_play'], 'rules': 'tromp-taylor', 'komi': float(ref['komi']),
        'boardXSize': 19, 'boardYSize': 19, 'maxVisits': 4096,
        'includePolicy': False, 'analysisPVLen': 4}, 'occupancy_policy')


def true_state(ref):
    if ref.get('rules') != 'tromp-taylor' or not math.isfinite(ref['komi']):
        raise ValueError('Unexpected adjudication rules/komi')
    env = GoEnvironment.from_record(ref, max_seconds=100000, max_turns=1000)
    legal, repetition = rules_v02.moves_for_board(env.board, env.to_play, env.history)
    if set(legal) != set(ref['legal_moves']) or set(repetition) != set(ref['superko_forbidden_moves']):
        raise ValueError('Authentic replay disagrees with frozen legality metadata')
    return env


def history(ref):
    game = sgf.Sgf_game.from_string(ref['clean_sgf'])
    board, moves = sgf_moves.get_setup_and_moves(game)
    if not board.is_empty() or len(moves) != ref['move_number']:
        raise ValueError('Unexpected setup or prefix length')
    return [[color.upper(), 'pass' if move is None else rules_v02.COLUMNS[move[1]] + str(move[0]+1)]
            for color, move in moves]


def reference_query(ref, forced=None):
    body = {'moves': history(ref), 'rules': 'tromp-taylor', 'komi': float(ref['komi']),
            'boardXSize': 19, 'boardYSize': 19, 'maxVisits': 4096,
            'includePolicy': False, 'analysisPVLen': 4}
    if forced is not None:
        if forced not in ref['legal_moves']:
            raise ValueError('Cannot evaluate a true-illegal forced action')
        body['allowMoves'] = [{'player': ref['to_play'],
                              'moves': ['pass' if forced == 'PASS' else forced], 'untilDepth': 1}]
    return identified(body, 'true_history_forced' if forced is not None else 'true_history_reference')


def local_legal(board, side):
    b = boards.Board(19)
    for color, move in initial_stones(board):
        b.play(int(move[1:])-1, rules_v02.COLUMNS.index(move[0]), color.lower())
    return set(rules_v02.moves_for_board(b, side, {rules_v02.key(b)})[0])


def create_cohort(upstream, refs):
    refmap = {r['position_id']: r for r in refs}
    rows, queries = [], {}
    for src in upstream:
        ref = refmap[src['position_id']]
        if src['state'] not in ARMS or src['game_id'] != ref['game_id']:
            raise ValueError('Unexpected arm/source membership')
        board = ref['board'] if src['state'] == 'oracle' else parse_board(src['upstream_raw_response'])
        if (board is not None) != src['upstream_valid']:
            raise ValueError('Original upstream validity does not reproduce')
        exact = board == ref['board'] if board is not None else False
        if exact != src['upstream_exact']:
            raise ValueError('Original upstream exactness does not reproduce')
        check = validate_setup(board)
        row = {'position_id': src['position_id'], 'game_id': src['game_id'], 'state': src['state'],
               'source_request_id': src['request_id'], 'source_request_sha256': digest(src),
               'upstream_valid': board is not None, 'upstream_exact': exact,
               'board': board, 'to_play': ref['to_play'], **check}
        if check['setup_admissible']:
            q = policy_query(board, ref)
            queries[q['id']] = q
            row['policy_query_id'] = q['id']
        rows.append(row)
    ids = [(r['position_id'], r['state']) for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate cohort row')
    return rows, [queries[k] for k in sorted(queries)]


def select_actions(cohort, refs, policy, references, known_policy_failures=None):
    """No quality information is available to the policy action selection rule."""
    refmap = {r['position_id']: r for r in refs}
    items, forced = [], {}
    for row in cohort:
        item = dict(row)
        ref = refmap[row['position_id']]
        rq = reference_query(ref)
        reference = references.get(rq['id'])
        item['reference_query_id'] = rq['id']
        item['reference_move'] = None
        item['reference_top5'] = []
        if reference is not None:
            verify_result(rq, reference)
            ranking = ranked(reference)
            item['reference_move'] = action(ranking[0]['move'])
            item['reference_top5'] = [action(m['move']) for m in ranking[:5]]
            if item['reference_move'] not in ref['legal_moves']:
                raise ValueError('Reference engine action disagrees with adjudicator')
            fq = reference_query(ref, item['reference_move'])
            forced[fq['id']] = fq
            item['forced_reference_id'] = fq['id']
        item['policy_move'] = None
        item['policy_status'] = row['status'] if not row['setup_admissible'] else 'pending_policy'
        item['true_legal'] = False
        if row.get('policy_query_id') in (known_policy_failures or {}):
            item['policy_status'] = 'known_engine_output_failure'
            item['policy_error'] = known_policy_failures[row['policy_query_id']]
        if row['setup_admissible'] and row['policy_query_id'] in policy:
            pq = policy_query(row['board'], ref)
            result = verify_result(pq, policy[row['policy_query_id']])
            move = action(ranked(result)[0]['move'])
            if move not in local_legal(row['board'], row['to_play']):
                raise ValueError('Policy output illegal on submitted setup; audit required')
            item['policy_move'] = move
            item['policy_status'] = 'completed'
            item['true_legal'] = move in ref['legal_moves']
            if item['true_legal']:
                fq = reference_query(ref, move)
                forced[fq['id']] = fq
                item['forced_selected_id'] = fq['id']
        items.append(item)
    return items, [forced[k] for k in sorted(forced)]


def quality_rows(items, forced):
    output = []
    for item in items:
        row = dict(item)
        row.update(score_gap=None, win_gap_pp=None, acceptable=None, quality_available=False)
        if (not row['setup_admissible'] or row['policy_status']=='known_engine_output_failure'
                or (row['policy_status'] == 'completed' and not row['true_legal'])):
            row['acceptable'] = False
        elif row['policy_status'] == 'completed' and row['true_legal']:
            a = forced.get(row.get('forced_reference_id'))
            b = forced.get(row.get('forced_selected_id'))
            if a is not None and b is not None:
                av = next(m for m in a['moveInfos'] if m['visits'] > 0)
                bv = next(m for m in b['moveInfos'] if m['visits'] > 0)
                sign = 1 if row['to_play'] == 'B' else -1
                row['score_gap'] = sign * (av['scoreLead'] - bv['scoreLead'])
                row['win_gap_pp'] = 100 * sign * (av['winrate'] - bv['winrate'])
                row['quality_available'] = True
                row['acceptable'] = row['score_gap'] <= 2.0
        output.append(row)
    return output


def eligible_cache(protocol, runtime):
    """One prespecified completed source per stage. No fallback cache search."""
    root = project_root()
    bindings = protocol['cache_policy']['allowed_source_files_sha256']
    verify_files(root, bindings)
    out = {}
    for stage in ('unrestricted', 'forced'):
        prefix = 'artifacts/rebuttal_20261112/engine/gpu_production/' + stage
        folder = root / prefix
        fp, receipt = load(folder/'fingerprint.json'), load(folder/'complete.json')
        for field in ('binary_sha256', 'network_sha256', 'config_sha256', 'launcher_sha256'):
            if fp[field] != runtime[field]:
                raise ValueError('Prespecified cache runtime mismatch: ' + field)
        queries = lines(folder/'queries.jsonl')
        raw = lines(folder/'raw_responses.jsonl')
        if (receipt.get('status') != 'complete' or receipt.get('queries') != len(queries)
                or receipt.get('queries_sha256') != sha(folder/'queries.jsonl')
                or receipt.get('raw_responses_sha256') != sha(folder/'raw_responses.jsonl')
                or receipt.get('fingerprint_sha256') != sha(folder/'fingerprint.json')):
            raise ValueError('Cache completion receipt mismatch')
        qmap = {q['id']: q for q in queries}
        if len(qmap) != len(queries) or len(raw) != len(queries):
            raise ValueError('Incomplete/duplicate cache membership')
        seen = set()
        for result in raw:
            qid = result.get('id')
            if qid not in qmap or qid in seen:
                raise ValueError('Duplicate/unknown cache response')
            seen.add(qid)
            q = qmap[qid]
            verify_result(q, result)
            if q['maxVisits'] != 4096:
                continue
            key = digest(payload(q))
            if key in out:
                raise ValueError('Multiple cached outcomes for a semantic query')
            out[key] = {'original_query': q, 'original_response': result,
                        'source_folder': prefix, 'source_receipt': receipt,
                        'source_receipt_sha256': sha(folder/'complete.json')}
    return out


def cached_for(queries, cache):
    results, provenance = {}, []
    for q in queries:
        match = cache.get(digest(payload(q)))
        if match:
            if payload(match['original_query']) != payload(q):
                raise ValueError('Cache semantic query mismatch')
            r = {**match['original_response'], 'id': q['id']}
            verify_result(q, r)
            results[q['id']] = r
            provenance.append({'id': q['id'], 'query_sha256': digest(q), **match})
    return results, provenance
