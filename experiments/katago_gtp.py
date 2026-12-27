"""Bounded local KataGo GTP with exact wire logging and no background server."""
import json
import os
import re
import select
import subprocess
import time
from pathlib import Path
from go_mllm_bench.rules_v02 import COLUMNS


class KataGo:
    def __init__(self, binary, model, config, log_dir, timeout=60):
        self.timeout=timeout; self.buffer=b''; self.counter=0
        log_dir=Path(log_dir); log_dir.mkdir(parents=True,exist_ok=True)
        self.error_file=(log_dir/'stderr.log').open('ab'); self.trace=(log_dir/'gtp.jsonl').open('a')
        self.process=subprocess.Popen([str(Path(binary).resolve()),'gtp','-model',str(Path(model).resolve()),'-config',str(Path(config).resolve())],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.error_file)

    def command(self, command, allow_error=False):
        self.counter+=1; identity=str(self.counter); start=time.monotonic()
        self.process.stdin.write((identity+' '+command+'\n').encode()); self.process.stdin.flush()
        while b'\n\n' not in self.buffer:
            left=self.timeout-(time.monotonic()-start)
            if left<=0 or not select.select([self.process.stdout],[],[],max(0,left))[0]:
                raise TimeoutError('KataGo command timeout: '+command.split()[0])
            data=os.read(self.process.stdout.fileno(),65536)
            if not data: raise RuntimeError('KataGo exited: inspect stderr')
            self.buffer+=data.replace(b'\r\n',b'\n')
        raw,self.buffer=self.buffer.split(b'\n\n',1); text=raw.decode().strip()
        self.trace.write(json.dumps({'command':command,'response':text,'seconds':time.monotonic()-start})+'\n'); self.trace.flush()
        if not text.startswith(('='+identity,'?'+identity)): raise ValueError('Mismatched GTP response')
        ok=text.startswith('='); payload=text[1+len(identity):].strip()
        if not ok and not allow_error: raise ValueError('KataGo rejected command: '+command+' -> '+payload)
        return (ok,payload) if allow_error else payload

    def board(self):
        rows={}; mapping={'.':'.','X':'B','O':'W'}
        for line in self.command('showboard').splitlines():
            tokens=line.split(maxsplit=1)
            if len(tokens)==2 and tokens[0].isdigit() and 1<=int(tokens[0])<=19:
                # KataGo appends recent-move digits directly to stones, e.g. O3.
                if re.sub(r'[.XO0-9\s]','',tokens[1]): raise ValueError('Unknown showboard annotation')
                cells=re.findall(r'[.XO]',tokens[1])
                if len(cells)!=19: raise ValueError('Incorrect showboard width')
                number=int(tokens[0])
                if number in rows: raise ValueError('Duplicate showboard row')
                rows[number]=''.join(mapping[t] for t in cells)
        if set(rows)!=set(range(1,20)): raise ValueError('Incomplete showboard result')
        return [rows[r] for r in range(19,0,-1)]

    def close(self):
        if self.process.poll() is None:
            try: self.command('quit')
            except Exception: self.process.terminate()
            try: self.process.wait(timeout=5)
            except subprocess.TimeoutExpired: self.process.kill(); self.process.wait()
        self.trace.close(); self.error_file.close()

    def __enter__(self): return self
    def __exit__(self,*_): self.close()
