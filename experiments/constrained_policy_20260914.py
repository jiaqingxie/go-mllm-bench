"""Versioned finite-action decoding; no policy training or engine ranking."""
import hashlib
import json
import time
from experiments.adapted_policy_20260914 import AdaptedPolicy
from go_mllm_bench.utils import sha256_file


class ActionTrie:
    def __init__(self, tokenizer, moves, eos):
        self.root = {}
        self.eos = eos
        self.maximum = 0
        assert moves and len(moves) == len(set(moves))
        for move in sorted(moves):
            answer = json.dumps({'move': move}, separators=(',', ':'))
            ids = tokenizer.encode(answer, add_special_tokens=False)
            assert tokenizer.decode(ids, skip_special_tokens=False) == answer
            node = self.root
            for token in ids:
                node = node.setdefault(token, {})
            node[eos] = {}
            self.maximum = max(self.maximum, len(ids) + 1)

    def allowed(self, prefix):
        node = self.root
        for token in prefix:
            if token not in node:
                raise ValueError('Generation left the frozen action trie')
            node = node[token]
        return sorted(node) or [self.eos]


class ConstrainedPolicy(AdaptedPolicy):
    def choose(self, text, image, moves=None, max_tokens=64):
        if moves is None:
            return self.generate(text, image, max_tokens=max_tokens)
        import torch
        system = 'You are a Go position analyst. Return only the requested JSON object, without markdown, commentary, or reasoning.'
        content = ([{'type': 'image', 'image': str(image)}] if image else []) + [{'type': 'text', 'text': text}]
        messages = [{'role': 'system', 'content': [{'type': 'text', 'text': system}]}, {'role': 'user', 'content': content}]
        begin = time.perf_counter()
        inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors='pt', enable_thinking=False)
        shapes = {k: list(v.shape) for k,v in inputs.items() if torch.is_tensor(v)}
        hashes = {k: hashlib.sha256(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                  for k,v in inputs.items() if torch.is_tensor(v)}
        inputs = inputs.to(self.model.device)
        n = inputs.input_ids.shape[-1]
        eos = self.model.generation_config.eos_token_id
        eos = eos[0] if isinstance(eos, list) else eos
        trie = ActionTrie(self.processor.tokenizer, moves, eos)
        assert trie.maximum <= max_tokens
        def allowed(batch_id, ids):
            return trie.allowed(ids[n:].tolist())
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                prefix_allowed_tokens_fn=allowed, eos_token_id=eos)
        answer = output[0,n:]
        response = self.processor.decode(answer, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        assert json.loads(response)['move'] in moves
        return dict(response=response, input_tokens=int(n), output_tokens=int(answer.numel()),
            latency_seconds=time.perf_counter()-begin, input_tensor_shapes=shapes, input_tensor_sha256=hashes,
            image_sha256=sha256_file(image) if image else None,
            prompt_sha256=hashlib.sha256((system+'\n'+text).encode()).hexdigest(),
            finish_reason='length' if answer.numel()>=max_tokens else 'stop',
            allowed_actions=sorted(moves), constraint='finite token trie; greedy token decoding, no engine scores')
