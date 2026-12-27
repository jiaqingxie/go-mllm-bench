"""Occupancy-only ledger for externally witnessed moves; never reads hidden state."""
from sgfmill import boards
from go_mllm_bench.rules_v02 import board_rows,COLUMNS
from go_mllm_bench.metrics import normalize_move
from go_mllm_bench.protocol_v02 import is_valid_board

class StateLedger:
    def __init__(self,grid,to_play):
        if not is_valid_board(grid) or to_play not in ['B','W']: raise ValueError('Invalid initial state')
        self.board=boards.Board(19); self.to_play=to_play
        self.board.apply_setup({(18-r,c) for r,row in enumerate(grid) for c,v in enumerate(row) if v=='B'},
            {(18-r,c) for r,row in enumerate(grid) for c,v in enumerate(row) if v=='W'},set())
        if self.rows()!=grid: raise ValueError('Initial state contains nonviable groups')
    def rows(self): return board_rows(self.board)
    def observe(self,side,move):
        normalized=normalize_move(move)
        if side!=self.to_play or normalized is None: raise ValueError('Invalid witnessed action')
        candidate=self.board.copy()
        if normalized!='PASS':
            r,c=int(normalized[1:])-1,COLUMNS.index(normalized[0])
            if candidate.get(r,c) is not None: raise ValueError('Witnessed placement conflicts with carried state')
            candidate.play(r,c,side.lower())
        self.board=candidate; self.to_play='W' if side=='B' else 'B'
        # Pre-start repetition history is unavailable to a visually initialized ledger.
        # The real environment adjudicates actions; this tool only applies accepted moves.
