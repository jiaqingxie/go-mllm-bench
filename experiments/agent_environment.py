"""Deterministic agent-environment prototype, NOT a completed MLLM game benchmark."""
from dataclasses import dataclass
import time
import math
from sgfmill import boards,sgf,sgf_moves
from go_mllm_bench import protocol_v02 as protocol
from go_mllm_bench.metrics import normalize_move
from go_mllm_bench.rules_v02 import board_rows,key,moves_for_board,COLUMNS


class InvalidAction(ValueError):
    pass


@dataclass
class ToolBudget:
    maximum: int
    used: int=0

    def consume(self):
        if self.maximum<0 or self.used>=self.maximum:
            raise InvalidAction('Tool-call budget exhausted')
        self.used+=1


class GoEnvironment:
    """19x19 Tromp-Taylor, positional superko, explicit failure and termination."""
    def __init__(self,komi=7.5,max_turns=400,max_seconds=600,clock=time.monotonic):
        if max_turns<1 or max_seconds<=0 or not math.isfinite(max_seconds) or not math.isfinite(komi):
            raise ValueError('Positive turn and wall-time budgets required')
        self.board=boards.Board(19); self.to_play='B'; self.history={key(self.board)}
        self.komi=komi; self.max_turns=max_turns; self.max_seconds=max_seconds
        self.clock=clock; self.started=clock(); self.turns=0; self.passes=0
        self.done=False; self.termination=None; self.events=[]

    @classmethod
    def from_record(cls,record,**kwargs):
        env=cls(komi=record['komi'],**kwargs)
        game=sgf.Sgf_game.from_string(record['clean_sgf'])
        board,moves=sgf_moves.get_setup_and_moves(game)
        if not board.is_empty():
            raise ValueError('Setup history not supported by this prototype')
        for color,move in moves:
            if color.upper()!=env.to_play:
                raise ValueError('History side mismatch')
            if move is not None:
                env.board.play(*move,color)
                state=key(env.board)
                if state in env.history:
                    raise ValueError('History superko violation')
                env.history.add(state)
                env.passes=0
            else:
                env.passes+=1
            env.to_play='W' if env.to_play=='B' else 'B'
        if board_rows(env.board)!=record['board'] or env.to_play!=record['to_play']:
            raise ValueError('History does not reconstruct reference state')
        if env.passes>=2:
            env.done=True; env.termination='two_passes'
        return env

    def legal_moves(self):
        return moves_for_board(self.board,self.to_play,self.history)[0]

    def check_time(self):
        if not self.done and self.clock()-self.started>=self.max_seconds:
            self.done=True; self.termination='wall_time_cap'
        return self.done

    def play(self,move):
        if self.check_time():
            raise InvalidAction('Episode already ended: '+str(self.termination))
        normalized=normalize_move(move)
        if normalized is None or normalized not in self.legal_moves():
            self.events.append({'turn':self.turns,'side':self.to_play,'attempt':move,'accepted':False})
            raise InvalidAction('Illegal or malformed move; state unchanged')
        before=key(self.board); side=self.to_play
        if normalized=='PASS':
            self.passes+=1
        else:
            self.board.play(int(normalized[1:])-1,COLUMNS.index(normalized[0]),side.lower())
            self.history.add(key(self.board)); self.passes=0
        self.turns+=1; self.to_play='W' if side=='B' else 'B'
        if self.passes==2:
            self.done=True; self.termination='two_passes'
        elif self.turns>=self.max_turns:
            self.done=True; self.termination='turn_cap'
        event={'turn':self.turns,'side':side,'move':normalized,'accepted':True,
               'state_changed':key(self.board)!=before,'termination':self.termination}
        self.events.append(event); return event

    def play_json(self,response):
        obj=protocol.parse(response)
        if obj is None or set(obj)!={'move'}:
            raise InvalidAction('Action must be strict JSON with the sole key move')
        return self.play(obj['move'])

    def observation(self,mode,render=None):
        context={'to_play':self.to_play,'komi':self.komi,'rules':'tromp-taylor','turn':self.turns}
        if mode=='oracle_state':
            return dict(context,board=board_rows(self.board))
        if mode=='vision':
            if render is None:
                raise ValueError('A validated renderer is required; never fall back to oracle state')
            return dict(context,image=render(self.board.copy()))
        raise ValueError('Unknown observation condition')

    def query_legality(self,move,budget):
        budget.consume()
        return {'legal':normalize_move(move) in self.legal_moves()}

    def black_area_lead(self):
        """Final area ownership after two passes; no winner at a turn/time cap."""
        if self.termination!='two_passes':
            raise ValueError('Incomplete episode has no scored result')
        grid=board_rows(self.board); seen=set(); area={'B':0,'W':0}
        for row in range(19):
            for col in range(19):
                if grid[row][col] in area:
                    area[grid[row][col]]+=1
                elif (row,col) not in seen:
                    stack=[(row,col)]; region=set(); border=set()
                    while stack:
                        point=stack.pop()
                        if point in region:
                            continue
                        region.add(point); r,c=point
                        for rr,cc in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)):
                            if 0<=rr<19 and 0<=cc<19:
                                value=grid[rr][cc]
                                if value=='.' and (rr,cc) not in region:
                                    stack.append((rr,cc))
                                elif value in area:
                                    border.add(value)
                    seen.update(region)
                    if len(border)==1:
                        area[next(iter(border))]+=len(region)
        return area['B']-area['W']-self.komi
