"""OLMoE policy, preserving its original unnormalized router and tokenizer."""
from .base import ModelAdapter

class OlmoeAdapter(ModelAdapter):
    architecture = "olmoe"
    unloaded_native_context = 4096
    tokenizer_files = ModelAdapter.tokenizer_files | {"special_tokens_map.json"}

    def validate_model_config(self, config, manifest):
        super().validate_model_config(config, manifest)
        if config.get("norm_topk_prob", False):
            raise ValueError("OLMoE normalized top-k variant is not implemented")

    def create_model(self, store, device, expert_execute, model_config, *, expert_layer_execute=None):
        from layerferry.models.olmoe import OlmoeModel
        return OlmoeModel(store, device, expert_execute, clip_qkv=model_config.get("clip_qkv"),
                          expert_layer_execute=expert_layer_execute)
