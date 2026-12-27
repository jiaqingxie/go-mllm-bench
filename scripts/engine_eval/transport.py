"""JSON analysis transport with durable intent, raw receipt, and no blind retry."""
import math
import os
from pathlib import Path
import queue
import subprocess
import threading
import time

from common import append, canonical, digest, lines, load, save, sha, strict_json, utc
from setup import action


class UnknownOutcome(RuntimeError):
    pass


def expected_player(q):
    return ('W' if q['moves'][-1][0] == 'B' else 'B') if q['moves'] else q.get('initialPlayer', 'B')


def verify_result(q, result):
    if type(result) is not dict or 'warning' in result or 'error' in result:
        raise ValueError('Engine error/warning requires audit')
    if result.get('id') != q['id'] or result.get('isDuringSearch') is not False:
        raise ValueError('Response identity/finality mismatch')
    if type(result.get('turnNumber')) is not int or result['turnNumber'] != len(q['moves']):
        raise ValueError('Wrong analyzed turn')
    root = result.get('rootInfo', {})
    if root.get('currentPlayer') != expected_player(q):
        raise ValueError('Wrong player at root, including empty White history')
    if type(root.get('visits')) is not int or root['visits'] != q['maxVisits']:
        raise ValueError('Root visit budget mismatch')
    info = result.get('moveInfos', [])
    if type(info) is not list or not info:
        raise ValueError('Missing moveInfos')
    moves, orders = set(), set()
    for m in info:
        move = action(m.get('move'))
        if move in moves or type(m.get('order')) is not int or m['order'] < 0 or m['order'] in orders:
            raise ValueError('Duplicate action/order or invalid ranking')
        moves.add(move)
        orders.add(m['order'])
        if type(m.get('visits')) is not int or m['visits'] < 0:
            raise ValueError('Invalid child visits')
        for field in ('scoreLead', 'winrate'):
            if type(m.get(field)) not in (int, float) or not math.isfinite(m[field]):
                raise ValueError('Missing/nonfinite action value')
        if not 0 <= m['winrate'] <= 1:
            raise ValueError('Invalid probability')
    if 0 not in orders or sorted(orders) != list(range(len(orders))):
        raise ValueError('Noncontiguous ordinal ranking')
    for field in ('scoreLead', 'winrate'):
        if type(root.get(field)) not in (int, float) or not math.isfinite(root[field]):
            raise ValueError('Missing/nonfinite root value')
    if not 0 <= root['winrate'] <= 1:
        raise ValueError('Invalid root probability')
    if 'allowMoves' in q:
        allowed = action(q['allowMoves'][0]['moves'][0])
        positive = [m for m in info if m['visits'] > 0]
        if len(positive) != 1 or action(positive[0]['move']) != allowed:
            raise ValueError('Singleton root restriction violated')
        if action(next(m for m in info if m['order'] == 0)['move']) != allowed:
            raise ValueError('Forced action is not the selected root action')
    return result


def ranked(result):
    return sorted(result['moveInfos'], key=lambda r: r['order'])


class Ledger:
    """A lock held by run_queries prevents concurrent writers for one output."""
    def __init__(self, folder, queries, namespace):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.queries = {q['id']: q for q in queries}
        if len(self.queries) != len(queries):
            raise ValueError('Duplicate query IDs')
        self.namespace = namespace
        binding = {'namespace': namespace, 'queries_sha256': digest(queries)}
        if (self.folder / 'binding.json').exists():
            if load(self.folder / 'binding.json') != binding:
                raise ValueError('Ledger namespace/query drift')
        else:
            save(self.folder / 'binding.json', binding)
        self.intents, self.responses = {}, {}
        for row in lines(self.folder / 'dispatch.jsonl'):
            qid = row['id']
            if qid in self.intents or qid not in self.queries:
                raise ValueError('Unknown/duplicate dispatch')
            if row['query_sha256'] != digest(self.queries[qid]) or row['namespace'] != namespace:
                raise ValueError('Dispatch identity drift')
            self.intents[qid] = row
        for row in lines(self.folder / 'raw_responses.jsonl'):
            result = strict_json(row['raw'])
            qid = result.get('id')
            if qid not in self.intents or qid in self.responses:
                raise ValueError('Unsolicited/duplicate raw response')
            if row['query_sha256'] != digest(self.queries[qid]) or row['raw_sha256'] != digest(row['raw']):
                raise ValueError('Raw receipt identity drift')
            self.responses[qid] = result
        self.finals = {qid: verify_result(self.queries[qid], r) for qid, r in self.responses.items()}
        unresolved = set(self.intents) - set(self.responses)
        if unresolved:
            raise UnknownOutcome('Unknown prior outcome; no redispatch: ' + ','.join(sorted(unresolved)))

    def dispatch(self, q):
        qid = q['id']
        if qid in self.intents or self.queries.get(qid) != q:
            raise ValueError('Repeated/unplanned dispatch')
        row = {'id': qid, 'query': q, 'query_sha256': digest(q),
               'namespace': self.namespace, 'dispatched_utc': utc()}
        append(self.folder / 'dispatch.jsonl', row)  # fsync BEFORE bytes go to process
        self.intents[qid] = row

    def receipt(self, raw, wire_persisted=False):
        # Direct callers persist here. The process reader must persist BEFORE
        # enqueueing, so a preceding validation failure cannot discard this line.
        if not wire_persisted:
            append(self.folder / 'wire_stream.jsonl', {'received_utc': utc(), 'raw': raw})
        result = strict_json(raw)
        qid = result.get('id')
        if qid not in self.intents or qid in self.responses:
            raise ValueError('Unknown/duplicate response ID')
        append(self.folder / 'raw_responses.jsonl', {
            'received_utc': utc(), 'id': qid, 'raw': raw, 'raw_sha256': digest(raw),
            'query_sha256': digest(self.queries[qid])})
        self.responses[qid] = result
        self.finals[qid] = verify_result(self.queries[qid], result)
        return qid


def run_queries(queries, folder, runtime, namespace, timeout=3600, factory=None):
    """Bounded asynchronous transport. factory is only for network-free CPU tests."""
    import fcntl
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'writer.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = Ledger(folder, queries, namespace)
        for field in ('binary', 'launcher', 'network', 'config'):
            if sha(runtime[field]) != runtime[field + '_sha256']:
                raise ValueError('Runtime binding drift: ' + field)
        stderr = '\n'.join(f.read_text() for f in folder.glob('stderr_*.log'))
        if 'WARNING' in stderr or 'Unused key' in stderr:
            raise ValueError('Prior engine stderr warning requires audit')
        todo = [q for q in queries if q['id'] not in ledger.finals]
        if not todo:
            if not (folder/'complete.json').exists():
                raise UnknownOutcome('Raw finals exist but process completion is unconfirmed; audit without redispatch')
            receipt=load(folder/'complete.json')
            if (receipt.get('queries')!=len(queries)
                    or receipt.get('binding_sha256')!=sha(folder/'binding.json')
                    or receipt.get('raw_sha256')!=sha(folder/'raw_responses.jsonl')
                    or receipt.get('wire_sha256')!=sha(folder/'wire_stream.jsonl')):
                raise ValueError('Known-response completion receipt mismatch')
            return ledger.finals
        command = [runtime['launcher'], 'analysis', '-config', runtime['config'], '-model', runtime['network']]
        sid = str(time.time_ns())
        save(folder / ('session_' + sid + '.json'), {
            'utc': utc(), 'command': command, 'runtime': runtime,
            'cpu_affinity': sorted(os.sched_getaffinity(0)),
            'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'remaining': len(todo), 'timeout_seconds': timeout})
        output = queue.Queue()
        with (folder / ('stderr_' + sid + '.log')).open('w') as error:
            p = (factory or subprocess.Popen)(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=error, text=True, bufsize=1, cwd=folder, env=os.environ.copy())
            ingestion = {'session': sid, 'persisted_lines': 0, 'stdout_eof': False, 'error': None}
            def reader():
                try:
                    for line in p.stdout:
                        # This is the sole process-stdout writer. fsync happens
                        # before publication to the consumer; the complete raw
                        # stream survives even if an earlier line halts scoring.
                        append(folder/'wire_stream.jsonl', {
                            'received_utc':utc(), 'session':sid,
                            'session_line':ingestion['persisted_lines'], 'raw':line})
                        ingestion['persisted_lines'] += 1
                        output.put(line)
                    ingestion['stdout_eof'] = True
                except Exception as exc:
                    ingestion['error'] = type(exc).__name__ + ': ' + str(exc)
                finally:
                    output.put(None)
            thread = threading.Thread(target=reader, daemon=True)
            thread.start()
            pending, sent = {}, 0
            try:
                while sent < len(todo) or pending:
                    while sent < len(todo) and len(pending) < runtime['concurrency']:
                        q = todo[sent]
                        ledger.dispatch(q)
                        pending[q['id']] = time.monotonic()
                        p.stdin.write(canonical(q) + '\n')
                        p.stdin.flush()
                        sent += 1
                    left = min(timeout - (time.monotonic() - t) for t in pending.values())
                    if left <= 0:
                        raise TimeoutError('Query timeout; pending outcomes are unknown, not retryable')
                    try:
                        raw = output.get(timeout=min(30, left))
                    except queue.Empty:
                        print(utc(), 'waiting', len(pending), 'queries', flush=True)
                        continue
                    if raw is None:
                        raise RuntimeError('Engine/reader exited with outstanding requests: '+str(ingestion['error']))
                    qid = ledger.receipt(raw, wire_persisted=True)
                    if qid not in pending:
                        raise ValueError('Response not pending in session')
                    append(folder / 'timing.jsonl', {'id': qid, 'seconds': time.monotonic()-pending.pop(qid), 'utc': utc()})
                    print(utc(), 'complete', len(ledger.finals), '/', len(queries), flush=True)
                p.stdin.close()
                p.wait(timeout=30)
                thread.join(timeout=5)
                if thread.is_alive() or ingestion['error'] or not ingestion['stdout_eof']:
                    raise RuntimeError('Raw stdout ingestion did not finish cleanly')
                if p.returncode:
                    raise RuntimeError('Engine nonzero exit')
                while not output.empty():
                    raw = output.get_nowait()
                    if raw is not None:
                        ledger.receipt(raw, wire_persisted=True)
                        raise ValueError('Unexpected extra response')
            finally:
                if p.poll() is None:
                    p.terminate()
                    try:
                        p.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait()
                # Termination closes stdout. Drain its buffered lines to the
                # durable wire stream before releasing the writer lock. These
                # lines remain UNACCEPTED; no implicit reconciliation/retry.
                thread.join(timeout=5)
                append(folder/'ingestion_sessions.jsonl', {
                    **ingestion, 'reader_alive':thread.is_alive(), 'finished_utc':utc()})
                if thread.is_alive() or ingestion['error']:
                    raise RuntimeError('Raw stdout retention incomplete; explicit audit required')
        stderr = '\n'.join(f.read_text() for f in folder.glob('stderr_*.log'))
        if 'WARNING' in stderr or 'Unused key' in stderr:
            raise ValueError('Engine stderr warning requires audit')
        save(folder / 'complete.json', {'queries': len(queries), 'binding_sha256': sha(folder/'binding.json'),
             'raw_sha256': sha(folder/'raw_responses.jsonl'),
             'wire_sha256': sha(folder/'wire_stream.jsonl'), 'completed_utc': utc()})
        return ledger.finals
