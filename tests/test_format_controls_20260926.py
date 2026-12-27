import json
import random
from experiments.format_controls_20260926 import BoardGrammar, static_prompt
from go_mllm_bench import protocol_v02 as protocol


class CharacterTokenizer:
    all_special_ids = [0]
    def __init__(self):
        alphabet = list(dict.fromkeys('{"board":[BW.]} ,invalid'))
        self.vocab = {s: i + 1 for i, s in enumerate(alphabet)}
        self.vocab.update({'BW.': 100, '","': 101, '....................': 102})
        self.inverse = {v: k for k, v in self.vocab.items()}
    def get_vocab(self):
        return self.vocab
    def decode(self, ids, **kwargs):
        return ''.join(self.inverse.get(i, '<EOS>') for i in ids)


def test_board_language_accepts_arbitrary_stones_and_rejects_bad_dimensions():
    tok = CharacterTokenizer()
    grammar = BoardGrammar(tok, 0)
    rng = random.Random(20260926)
    for board in [['B' * 19] * 19, ['W' * 19] * 19, ['.' * 19] * 19,
                  [''.join(rng.choice('BW.') for _ in range(19)) for _ in range(19)]]:
        text = json.dumps({'board': board}, separators=(',', ':'))
        assert grammar.advance_text(0, text) == grammar.end
        state = 0
        for c in text:
            assert 0 not in grammar.transitions[state]
            state = grammar.transitions[state][tok.vocab[c]]
        assert grammar.choices[state] == [0]
    for board in [['.' * 19] * 18, ['.' * 20] * 19, ['X' * 19] * 19]:
        assert grammar.advance_text(0, json.dumps({'board': board}, separators=(',', ':'))) is None
    assert grammar.advance_text(0, '{"other":[]}') is None
    assert grammar.maximum_tokens < 1024


def test_merged_tokens_cannot_cross_row_boundary_illegally():
    grammar = BoardGrammar(CharacterTokenizer(), 0)
    state = grammar.advance_text(0, '{"board":["')
    assert 100 in grammar.transitions[state]
    assert 102 not in grammar.transitions[state]  # Twenty dots exceed one row.
    assert 101 not in grammar.transitions[state]  # Cannot end an empty row.


def test_prompt_only_changes_output_contract(tmp_path):
    ref = {'to_play': 'B', 'komi': 7.5, 'last_move': 'D4', 'superko_forbidden_moves': ['A1'],
           'board': ['.' * 19] * 19, 'clean_sgf': '(;SZ[19];B[dd])', 'image_path': 'x.png'}
    for modality in ('image', 'board_text', 'sgf'):
        original, original_image = protocol.prompt(ref, 'katago', modality, tmp_path)
        assert static_prompt(ref, modality, tmp_path, 'full_json') == (original, original_image)
        prefix = original[:-len(protocol.INSTRUCTIONS['katago'])]
        for arm in ('move_only_example', 'move_only_no_example'):
            text, image = static_prompt(ref, modality, tmp_path, arm)
            assert text.startswith(prefix)
            assert image == original_image
            assert 'top_moves' not in text and 'black_winrate' not in text
        assert '"D4"' in static_prompt(ref, modality, tmp_path, 'move_only_example')[0]
        assert '"D4"' not in static_prompt(ref, modality, tmp_path, 'move_only_no_example')[0]


def test_invalid_board_zero_credit_and_stale_board_changes():
    from report_format_controls_20260926 import tracking_score
    before = ['.' * 19] * 19
    after = ['B' + '.' * 18] + before[1:]
    invalid = tracking_score(before, after, '{"board":["B"]}')
    assert invalid['schema'] == invalid['cell_correct'] == invalid['changed_correct'] == 0
    stale = tracking_score(before, after, json.dumps({'board': before}))
    assert stale['schema'] == 1 and stale['cell_correct'] == 360
    assert stale['changed'] == 1 and stale['changed_correct'] == 0 and stale['copy_previous'] == 1


def test_best_field_diagnostic_does_not_upgrade_strict_contract():
    from report_format_controls_20260926 import static_score
    ref = {'target': {'best_move': 'D4', 'top_moves': ['D4', 'Q16']}, 'legal_moves': ['D4', 'PASS']}
    score = static_score(ref, '{"best_move":"D4","top_moves":[]}', 'full_json')
    assert score['schema'] == score['teacher_hit5_strict'] == 0
    assert score['teacher_hit5_best_field'] == score['legal_best_field'] == 1
    score = static_score(ref, '{"best_move":"Q16"}', 'move_only_example')
    assert score['schema'] == score['teacher_hit5_strict'] == 1 and score['legal_strict'] == 0


def test_overflowing_value_is_invalid_without_losing_move_diagnostic():
    from report_format_controls_20260926 import static_score
    ref = {'target': {'best_move': 'D4', 'top_moves': ['D4']}, 'legal_moves': ['D4']}
    response = json.dumps({'best_move': 'D4', 'top_moves': ['D4'], 'black_winrate': 0.5, 'black_score_lead': 10 ** 400})
    score = static_score(ref, response, 'full_json')
    assert score['schema'] == score['teacher_hit5_strict'] == 0
    assert score['teacher_hit5_best_field'] == 1
