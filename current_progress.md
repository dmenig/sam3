# SAM3 TensorRT Multi-Module Optimization


## Quick Start - Use Optimized SAM3
We use the tensorrt container "sam3-tensorrt" already running for everything. 
```python
# Option 1: One command to build and optimize everything!
import subprocess

# Step 1: Build all TensorRT engines (one-time, 15-25 min)
subprocess.run([
    "docker", "exec", "sam3-tensorrt",
    "python3", "/workspace/sam3/build_all_tensorrt_engines_v4_final.py"
])

# Step 2: Apply all optimizations
subprocess.run([
    "docker", "exec", "sam3-tensorrt",
    "python3", "/workspace/sam3/apply_all_tensorrt_optimization.py"
])

# Option 2: In Python
import torch
from tensorrt_all_modules_wrapper import replace_all_with_tensorrt

# Load SAM3
sam3_model = build_sam3_video_model(device='cuda')

# Replace working modules with TensorRT
originals = replace_all_with_tensorrt(
    sam3_model, 
    engine_dir="/workspace/sam3/tensorrt_optimized",
    skip_missing=True
)

# Use normally - Transformer & Prompt encoders now in TensorRT!
```

## Key Files

### 🆕 All-TensorRT Scripts (NEW - Recommended)
- **`build_all_tensorrt_engines_v4_final.py`** - Build TensorRT engines with all patches applied
- **`tensorrt_all_modules_wrapper.py`** - TensorRT wrappers for all modules
- **`apply_all_tensorrt_optimization.py`** - Apply all TensorRT optimizations
- **`benchmark_all_tensorrt.py`** - Comprehensive benchmarks

### TensorRT Status (4/5 modules working - All optimizable modules DONE!)
- **`tensorrt_optimized/transformer_ultra_dynamic.trt`** - ✅ Transformer (45MB) - WORKING
- **`tensorrt_optimized/prompt_encoder_v4.trt`** - ✅ Prompt encoder (600KB) - WORKING (Rebuilt with dynamic shapes)
- **`tensorrt_optimized/memory_encoder_v4.trt`** - ✅ Memory Encoder (3.8MB) - WORKING (Fixed Myelin crash via clean process isolation)
- **`tensorrt_optimized/mask_decoder_v4.trt`** - ✅ Mask Decoder (10MB) - WORKING (Fixed attention & graph export via clean process isolation)
- **`detector_backbone.trt`** - ❌ SKIPPED - VL backbone too large, OOM during export

## Attempted Solutions
✅ ONNX opset 14, 16, 17, 18, 20 tested
✅ LayerNorm2d → TensorRTLayerNorm (Permute+LN+Permute) replacement
✅ CXBlock → TensorRTCompatibleCXBlock (Conv2d 1x1) replacement
✅ Removed dynamic Resize from ONNX graph (handled in runtime wrapper)
✅ Manual attention implementation
✅ Disabled antialias interpolation
✅ FP16 and FP32 modes tested
✅ **Process Isolation:** Extracting weights and building engines in a clean, separate process resolved environment corruption/Myelin crashes.

## Commands

### Build All TensorRT Engines (one-time, ~10 min)
```bash
docker exec sam3-tensorrt python3 /workspace/sam3/build_all_tensorrt_engines_v4_final.py
```

### Apply All-TensorRT Optimizations
```bash
docker exec sam3-tensorrt python3 /workspace/sam3/apply_all_tensorrt_optimization.py
```

### Benchmark Performance
```bash
docker exec sam3-tensorrt python3 /workspace/sam3/benchmark_all_tensorrt.py
```

### Monitor TensorRT Build (with busy polling, no sleep loops)
```bash
# Start build in background and actively monitor it
docker exec sam3-tensorrt python3 /workspace/sam3/build_all_tensorrt_engines_v4_final.py 2>&1 | tee /tmp/tensorrt_build_v4.log &

# Busy-wait monitoring (never sleep in a for loop!)
while docker exec sam3-tensorrt ps aux 2>/dev/null | grep -q "python3.*build_all_tensorrt"; do 
  sleep 5
done
echo "✅ Build finished"
tail -100 /tmp/tensorrt_build_v4.log
```
---
We want all optimizable layers in tensorrt. DON‹'t stop until all modules are in tensorrt. Never sleep in a for loop. use the polling command.

never edit this file. only ask the user if you can edit it if you need to

Layernorms are supposed to be optimizable in tensorrt. Use latest version of everything to be able to optimize all layers. opset, onnx, etc...

To be perfectly clear, we don't want toech.compile only, we wanr actually tensorrt optimization. Never settle for less 

Don.t create any .md document to report results or document anything or any summary.

You can't create a hybrid approach between torch.compile and tensorrt
 You need to have tensorrt  enabled on eveyrthing. with work, it' should be compatinle with everything. 

 You need to account for dynamic shapes without fixing the shapes rto a fixed size.
You can replace sam3 original code as long as the inputs and outputs won't change and the logic either whatsoever, for implementation and compatibility purposes.
 Use latest torch 2.9.
Use latest version of everything. Layernorm is hard to deal with but it's supposed to be optimizeablr with tensorrt and latest version of everything. Look online for how to do it. Don't abandon or fallback.