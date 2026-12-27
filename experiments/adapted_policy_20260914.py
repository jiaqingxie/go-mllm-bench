"""Read-only adapter loading for the versioned transfer experiments."""
from pathlib import Path
from experiments.native_policy import NativePolicy
from go_mllm_bench.utils import sha256_file
class AdaptedPolicy(NativePolicy):
    def __init__(self,model_path,adapter=None,expected_hash=None):
        super().__init__(model_path)
        self.meta['adapter_sha256']=None
        if adapter:
            from peft import PeftModel
            digest=sha256_file(Path(adapter)/'adapter_model.safetensors')
            assert expected_hash==digest
            self.model=PeftModel.from_pretrained(self.model,adapter,is_trainable=False).eval()
            self.meta['adapter_sha256']=digest
        self.meta['adapter_policy_sha256']=sha256_file(__file__)
