"""
gptoss.py

Class definition for GPT-OSS models using HuggingFace transformers.
Simple backbone implementation focusing on adapter training with frozen LLM.
"""

from typing import Optional, Sequence, Type
import torch
from torch import nn
from transformers import AutoModelForCausalLM

from prismatic.models.backbones.llm.base_llm import HFCausalLLMBackbone
from prismatic.models.backbones.llm.prompting import PromptBuilder, PurePromptBuilder

# Registry for GPT-OSS Models
GPTOSS_MODELS = {
    "gptoss-20b": {
        "llm_family": "gptoss",
        "llm_cls": AutoModelForCausalLM,
        "hf_hub_path": "openai/gpt-oss-20b"
    },
    "gptoss-120b": {
        "llm_family": "gptoss", 
        "llm_cls": AutoModelForCausalLM,
        "hf_hub_path": "openai/gpt-oss-120b"
    },
}


class GPTOSSLLMBackbone(HFCausalLLMBackbone):
    def __init__(
        self,
        llm_backbone_id: str,
        llm_max_length: int = 2048,
        hf_token: Optional[str] = None,
        inference_mode: bool = False,
        use_flash_attention_2: bool = True,
    ) -> None:
        super().__init__(
            llm_backbone_id,
            llm_max_length=llm_max_length,
            hf_token=hf_token,
            inference_mode=inference_mode,
            use_flash_attention_2=use_flash_attention_2,
            **GPTOSS_MODELS[llm_backbone_id],
        )
        
        # Since we're keeping LLM frozen for adapter training, freeze all parameters
        if not inference_mode:
            for param in self.llm.parameters():
                param.requires_grad = False
            print(f"[GPT-OSS] Froze all LLM parameters for adapter training")

    @property
    def prompt_builder_fn(self) -> Type[PromptBuilder]:
        # Start with simple prompting - will test compatibility
        return PurePromptBuilder

    @property 
    def transformer_layer_cls(self) -> Type[nn.Module]:
        # Return the transformer layer class for FSDP wrapping
        return self.llm.model.layers[0].__class__

    @property
    def half_precision_dtype(self) -> torch.dtype:
        """GPT-OSS supports bfloat16."""
        return torch.bfloat16

    @property
    def last_layer_finetune_modules(self) -> Sequence[nn.Module]:
        """Return modules for last-layer fine-tuning (not used in adapter training)."""
        return (self.llm.model.embed_tokens, self.llm.model.layers[-1], self.llm.lm_head)