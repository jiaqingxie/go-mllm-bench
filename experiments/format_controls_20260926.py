"""Syntax-only board decoding and frozen single-move prompt interventions.

The board grammar has no access to positions, legality, moves, or teacher labels.
It accepts any canonical 19 x 19 B/W/. board, including impossible positions.
"""
import hashlib
import json
import time

from experiments.adapted_policy_20260914 import AdaptedPolicy
from go_mllm_bench import protocol_v02 as protocol
from go_mllm_bench.utils import sha256_file

STATIC_ARMS = ('full_json', 'move_only_example', 'move_only_no_example')
MOVE_INSTRUCTIONS = {
    'move_only_example': 'Predict the fixed KataGo teacher. Return {"best_move":"D4"}, replacing the example value with your prediction (or PASS). Use only this key.',
    'move_only_no_example': 'Predict the fixed KataGo teacher. Return a JSON object with exactly one key, best_move, whose value is your predicted GTP coordinate or PASS. No other keys or commentary.',
}


def static_prompt(record, modality, release, arm):
    text, image = protocol.prompt(record, 'katago', modality, release)
    if arm == 'full_json':
        return text, image
    if arm not in MOVE_INSTRUCTIONS:
        raise ValueError('Unknown intervention')
    original = protocol.INSTRUCTIONS['katago']
    assert text.endswith(original)
    return text[:-len(original)] + MOVE_INSTRUCTIONS[arm], image


class BoardGrammar:
    """Deterministic character automaton lifted to complete tokenizer tokens."""
    def __init__(self, tokenizer, eos):
        self.eos = eos
        self.slots = [frozenset(c) for c in '{"board":["']
        for row in range(19):
            self.slots.extend([frozenset('BW.')] * 19)
            self.slots.extend(frozenset(c) for c in ('","' if row < 18 else '"]}'))
        self.end = len(self.slots)
        alphabet = set(''.join(''.join(s) for s in self.slots))
        special = set(tokenizer.all_special_ids)
        tokens = {}
        for token_id in set(tokenizer.get_vocab().values()):
            if token_id in special:
                continue
            text = tokenizer.decode([token_id], skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False)
            if text and set(text) <= alphabet:
                tokens[token_id] = text
        self.transitions = []
        self.choices = []
        for state in range(self.end + 1):
            row = {}
            if state == self.end:
                row[eos] = self.end
            else:
                for token_id, text in tokens.items():
                    after = self.advance_text(state, text)
                    if after is not None:
                        row[token_id] = after
            if not row:
                raise ValueError(f'Grammar dead end at {state}')
            self.transitions.append(row)
            self.choices.append(sorted(row))
        # Each character must be representable. This bounds the longest path
        # by the character count plus EOS, below the frozen 1024-token budget.
        for c in alphabet:
            assert c in tokens.values(), ('Missing character token', c)
        self.maximum_tokens = self.end + 1
        assert self.maximum_tokens <= 1024
        self.meta = {'language': 'canonical sole-key board JSON; 19 strings of 19 B/W/. characters',
                     'states': self.end + 1, 'maximum_tokens': self.maximum_tokens,
                     'token_transition_sha256': hashlib.sha256(json.dumps(self.transitions, sort_keys=True).encode()).hexdigest(),
                     'position_dependent': False, 'legality_assistance': False}

    def advance_text(self, state, text):
        if state + len(text) > self.end:
            return None
        for c in text:
            if c not in self.slots[state]:
                return None
            state += 1
        return state

    def callback(self, prompt_length):
        # Batch size one; tolerate a prefix reset without reusing a wrong state.
        prior, state = [], 0
        def allowed(batch_id, ids):
            nonlocal prior, state
            if batch_id != 0:
                raise ValueError('Board grammar expects batch size one')
            prefix = ids[prompt_length:].tolist()
            if prefix[:len(prior)] != prior:
                prior, state = [], 0
            for token_id in prefix[len(prior):]:
                state = self.transitions[state][token_id]
            prior = prefix
            return self.choices[state]
        return allowed


class FormatPolicy(AdaptedPolicy):
    def __init__(self, model_path, adapter=None, expected_hash=None):
        super().__init__(model_path, adapter, expected_hash)
        eos = self.model.generation_config.eos_token_id
        self.eos = eos[0] if isinstance(eos, list) else eos
        self.grammar = BoardGrammar(self.processor.tokenizer, self.eos)
        self.meta['board_grammar'] = self.grammar.meta

    def answer(self, text, image=None, *, max_tokens, syntax=False):
        import torch
        content = ([{'type': 'image', 'image': str(image)}] if image else []) + [{'type': 'text', 'text': text}]
        turns = [{'role': 'system', 'content': [{'type': 'text', 'text': protocol.SYSTEM}]},
                 {'role': 'user', 'content': content}]
        start = time.perf_counter()
        inputs = self.processor.apply_chat_template(turns, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors='pt', enable_thinking=False)
        inputs.pop('token_type_ids', None)
        hashes = {k: hashlib.sha256(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                  for k, v in inputs.items() if torch.is_tensor(v)}
        inputs = inputs.to(self.model.device)
        n = inputs.input_ids.shape[-1]
        options = {'eos_token_id': self.eos}  # Identical raw and syntax EOS.
        if syntax:
            assert max_tokens >= self.grammar.maximum_tokens
            options['prefix_allowed_tokens_fn'] = self.grammar.callback(n)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, **options)
        answer = output[0, n:]
        response = self.processor.decode(answer, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if syntax and not protocol.valid_schema(protocol.parse(response), 'board'):
            raise RuntimeError('Board grammar implementation failed; abort experiment')
        return {'response': response, 'input_tokens': int(n), 'output_tokens': int(answer.numel()),
                'latency_seconds': time.perf_counter() - start, 'input_tensor_sha256': hashes,
                'image_sha256': sha256_file(image) if image else None,
                'prompt_sha256': hashlib.sha256((protocol.SYSTEM + '\n' + text).encode()).hexdigest(),
                'finish_reason': 'length' if answer.numel() >= max_tokens else 'stop',
                'constraint': 'board_syntax_only' if syntax else 'none'}
