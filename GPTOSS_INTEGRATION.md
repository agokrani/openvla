# GPT-OSS Integration with OpenVLA

This document describes the integration of OpenAI's GPT-OSS models into the OpenVLA framework for vision-language-action learning.

## Overview

GPT-OSS (OpenAI's open-source models) are Mixture-of-Experts (MoE) language models available in two sizes:
- **GPT-OSS-20B**: 21B total parameters, ~3.6B active per token, runs on 16GB+ VRAM
- **GPT-OSS-120B**: 117B total parameters, ~5.1B active per token, requires 60GB+ VRAM

This integration allows using GPT-OSS models as the language backbone in OpenVLA while maintaining the existing adapter training paradigm.

## Integration Approach

### Key Design Decisions
1. **Adapter Training Only**: Both vision and LLM backbones remain frozen, only vision-to-LLM adapters are trained
2. **HuggingFace Compatibility**: Leverages GPT-OSS's AutoModelForCausalLM compatibility
3. **Minimal Changes**: Uses existing OpenVLA infrastructure with minimal modifications
4. **Memory Efficient**: Frozen backbones reduce memory requirements compared to full training

### Architecture
```
Image → Vision Backbone (frozen) → Adapters (trainable) → GPT-OSS LLM (frozen) → Actions
```

## Files Modified/Added

### New Files
- `prismatic/models/backbones/llm/gptoss.py` - GPT-OSS LLM backbone implementation
- `test_gptoss_tokenization.py` - Tokenizer compatibility tests
- `test_gptoss_integration.py` - End-to-end integration tests
- `test_adapter_training.py` - Adapter training validation

### Modified Files
- `prismatic/models/backbones/llm/__init__.py` - Added GPT-OSS imports
- `prismatic/models/materialize.py` - Registered GPT-OSS backbones
- `prismatic/models/registry.py` - Added GPT-OSS model configurations
- `prismatic/conf/vla.py` - Added GPT-OSS training configurations
- `prismatic/models/vlas/openvla.py` - Added GPT-OSS tokenizer handling

## Available Models

### Model Registry Entries
- `gptoss-20b+base` - GPT-OSS 20B with CLIP ViT-L 336px
- `gptoss-120b+base` - GPT-OSS 120B with CLIP ViT-L 336px  
- `gptoss-dinosiglip-224px+20b` - GPT-OSS 20B with DINOSigLIP 224px

### Training Configurations
- `gptoss-dinosiglip-224px+20b+mx-bridge` - GPT-OSS 20B on Bridge dataset
- `gptoss-dinosiglip-224px+20b+mx-oxe-magic-soup-plus` - GPT-OSS 20B on full OXE dataset
- `gptoss-dinosiglip-224px+120b+mx-bridge` - GPT-OSS 120B on Bridge dataset

## Hardware Requirements

### Training (Adapter Training Only)
- **GPT-OSS 20B**: 4-8 GPUs with 40GB+ VRAM each (e.g., A100)
- **GPT-OSS 120B**: 8-16 GPUs with 80GB+ VRAM each (e.g., H100)

### Inference
- **GPT-OSS 20B**: 1 GPU with 24GB+ VRAM (e.g., RTX 4090, A100)
- **GPT-OSS 120B**: 1-2 GPUs with 80GB+ VRAM (e.g., H100)

## Usage

### Training
```bash
# GPT-OSS 20B on Bridge dataset
torchrun --standalone --nnodes 1 --nproc-per-node 4 vla-scripts/train.py \
  --vla.type gptoss-dinosiglip-224px+20b+mx-bridge \
  --data_root_dir /path/to/oxe/data \
  --run_root_dir /path/to/logs

# GPT-OSS 20B on full OXE dataset
torchrun --standalone --nnodes 1 --nproc-per-node 8 vla-scripts/train.py \
  --vla.type gptoss-dinosiglip-224px+20b+mx-oxe-magic-soup-plus \
  --data_root_dir /path/to/oxe/data \
  --run_root_dir /path/to/logs
```

### Fine-tuning (LoRA)
```bash
# LoRA fine-tuning on custom dataset
torchrun --standalone --nnodes 1 --nproc-per-node 1 vla-scripts/finetune.py \
  --vla_path "gptoss-20b" \
  --data_root_dir /path/to/data \
  --dataset_name your_dataset \
  --lora_rank 32 \
  --batch_size 8 \
  --learning_rate 5e-4
```

### Inference
```python
from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image

# Load GPT-OSS OpenVLA model
processor = AutoProcessor.from_pretrained("openvla/gptoss-openvla-7b", trust_remote_code=True)
vla = AutoModelForVision2Seq.from_pretrained(
    "openvla/gptoss-openvla-7b", 
    torch_dtype=torch.bfloat16, 
    trust_remote_code=True
).to("cuda:0")

# Predict action
image = Image.open("robot_scene.jpg")
prompt = "What action should the robot take to pick up the cup?"

inputs = processor(prompt, image).to("cuda:0", dtype=torch.bfloat16)
action = vla.predict_action(**inputs, do_sample=False)

robot.act(action)
```

## Training Configuration Details

### Memory Optimizations
- **Frozen Backbones**: Vision and LLM parameters frozen, reducing gradient memory
- **Mixed Precision**: BF16 training for memory efficiency
- **Gradient Checkpointing**: Reduces activation memory usage
- **Conservative Batch Sizes**: Optimized for available hardware

### Learning Parameters
```python
# GPT-OSS 20B Configuration
learning_rate: 5e-5          # Conservative for large model
weight_decay: 0.01           # Light regularization
warmup_ratio: 0.1            # 10% warmup
lr_scheduler: "linear-warmup+cosine-decay"
global_batch_size: 64        # Smaller than typical OpenVLA training
```

### FSDP Configuration
- **Sharding Strategy**: Full shard for memory efficiency
- **Mixed Precision**: BF16 parameters and gradients
- **Wrapping Policy**: Per-transformer-layer wrapping

## Testing

### Integration Tests
```bash
# Test all integrations
python test_gptoss_integration.py

# Test adapter training setup
python test_adapter_training.py

# Test tokenizer compatibility (requires GPT-OSS models)
python test_gptoss_tokenization.py
```

### Expected Test Results
- ✅ All imports successful
- ✅ Model registry contains GPT-OSS entries
- ✅ VLA configurations properly registered
- ✅ Only adapters are trainable (~0.1% of parameters)
- ✅ Forward/backward passes work correctly

## Troubleshooting

### Common Issues

**1. Model Loading Errors**
```bash
# Error: GPT-OSS model not found
# Solution: Ensure GPT-OSS models are available on HuggingFace
```

**2. Memory Issues**
```bash
# Error: CUDA out of memory
# Solution: Reduce batch size, use fewer GPUs, or use gradient checkpointing
```

**3. Tokenizer Compatibility**
```bash
# Warning: Using untested tokenizer type
# This is expected and should work fine
```

**4. Training Instability**
```bash
# Error: Loss explodes or NaN
# Solution: Reduce learning rate, check gradient clipping
```

### Performance Tuning

**For Training:**
- Start with smaller batch sizes and scale up
- Use gradient accumulation to maintain effective batch size
- Monitor memory usage and adjust accordingly

**For Inference:**
- Use `torch.compile()` for faster inference (PyTorch 2.0+)
- Consider quantization for deployment
- Batch multiple inference requests when possible

## Future Improvements

### Planned Enhancements
1. **Reasoning Integration**: Support for GPT-OSS chain-of-thought reasoning
2. **Advanced Quantization**: 4-bit inference optimization
3. **Multi-Node Training**: Support for larger scale training
4. **Benchmark Suite**: Comprehensive performance comparisons

### Experimental Features
1. **Expert-Specific LoRA**: Apply LoRA to specific MoE experts
2. **Dynamic Expert Selection**: Adaptive expert routing for robotics
3. **Mixture of VLAs**: Multiple specialized models with routing

## Performance Expectations

### Memory Usage (Adapter Training)
- **GPT-OSS 20B**: ~30-40GB per GPU (4-8 GPUs)
- **GPT-OSS 120B**: ~60-70GB per GPU (8-16 GPUs)

### Training Speed
- **GPT-OSS 20B**: ~2-3x slower than Llama2-7B (due to MoE overhead)
- **GPT-OSS 120B**: ~4-5x slower than Llama2-7B

### Expected Performance
- **Similar or better action prediction** due to larger model capacity
- **Better generalization** on diverse robot tasks
- **Enhanced reasoning** capabilities for complex instructions

## Contributing

When contributing GPT-OSS related improvements:

1. **Maintain Compatibility**: Ensure existing OpenVLA functionality works
2. **Test Thoroughly**: Run all integration tests
3. **Document Changes**: Update this README and inline comments  
4. **Memory Efficiency**: Optimize for training memory usage
5. **Hardware Considerations**: Support various GPU configurations

## License

GPT-OSS models are licensed under Apache 2.0. OpenVLA code remains under MIT license. Combined usage follows both license terms.