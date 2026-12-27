"""Pinned local base-policy inference for new, separately frozen developer studies."""
import hashlib
import json
import time
from pathlib import Path
from go_mllm_bench.utils import sha256_file


class NativePolicy:
    def __init__(self, path):
        import torch
        import transformers
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, InternVLForConditionalGeneration
        if not torch.cuda.is_available(): raise ValueError('CUDA worker required')
        torch.set_num_threads(4)
        path=Path(path); kind=json.loads((path/'config.json').read_text())['model_type']
        classes={'qwen3_vl':Qwen3VLForConditionalGeneration,'internvl':InternVLForConditionalGeneration}
        args=({'min_pixels':200704,'max_pixels':802816} if kind=='qwen3_vl' else {'crop_to_patches':True,'min_patches':1,'max_patches':12})
        weights={p.name:sha256_file(p) for p in sorted(path.glob('*.safetensors'))}
        source=path/'go_mllm_source.json'
        if source.exists():
            for name,entry in json.loads(source.read_text())['files'].items():
                if name.endswith('.safetensors'): assert weights[name]==entry['sha256']
        elif path.name=='Qwen3-VL-4B-Instruct':
            assert weights=={'model-00001-of-00002.safetensors':'30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9',
                'model-00002-of-00002.safetensors':'046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6'}
        else: raise ValueError('Unpinned model')
        self.model=classes[kind].from_pretrained(path,torch_dtype=torch.bfloat16,device_map='auto',attn_implementation='sdpa',local_files_only=True).eval()
        self.processor=AutoProcessor.from_pretrained(path,local_files_only=True,**args)
        self.meta={'model':path.name,'weight_sha256':weights,'processor_args':args,'transformers':transformers.__version__,
            'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),
            'dtype':'bfloat16','attention':'sdpa','do_sample':False,'enable_thinking':False,
            'policy_runner_sha256':sha256_file(__file__),'generation_config':self.model.generation_config.to_dict()}

    def generate(self, text, image=None, *, system='You are a Go position analyst. Return only the requested JSON object, without markdown, commentary, or reasoning.', max_tokens=512):
        import torch
        content=([{'type':'image','image':str(image)}] if image else [])+[{'type':'text','text':text}]
        messages=([{'role':'system','content':[{'type':'text','text':system}]}] if system else [])+[{'role':'user','content':content}]
        begin=time.perf_counter()
        inputs=self.processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
            return_dict=True,return_tensors='pt',enable_thinking=False)
        shapes={k:list(v.shape) for k,v in inputs.items() if torch.is_tensor(v)}
        hashes={k:hashlib.sha256(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() for k,v in inputs.items() if torch.is_tensor(v)}
        inputs=inputs.to(self.model.device); n=inputs.input_ids.shape[-1]
        with torch.inference_mode(): output=self.model.generate(**inputs,max_new_tokens=max_tokens,do_sample=False)
        answer=output[0,n:]
        return {'response':self.processor.decode(answer,skip_special_tokens=True,clean_up_tokenization_spaces=False),
            'input_tokens':int(n),'output_tokens':int(answer.numel()),'latency_seconds':time.perf_counter()-begin,
            'input_tensor_shapes':shapes,'input_tensor_sha256':hashes,'image_sha256':sha256_file(image) if image else None,
            'prompt_sha256':hashlib.sha256(((system or '')+'\n'+text).encode()).hexdigest(),
            'finish_reason':'length' if answer.numel()>=max_tokens else 'stop'}
