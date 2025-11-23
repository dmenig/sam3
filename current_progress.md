# SAM3 TensorRT Multi-Module Optimization


## Quick Start - Use Optimized SAM3
We use the tensorrt container "sam3-tensorrt" already running for everything. You're not in the container, you're outside of it.

```bash
docker exec sam3-tensorrt python3 /workspace/sam3/build_all_tensorrt_engines_v4_final.py
```

## Key Files

### 🆕 All-TensorRT Scripts (NEW - Recommended)
- **`build_all_tensorrt_engines_v4_final.py`** - Build TensorRT engines with all patches applied
- **`tensorrt_all_modules_wrapper.py`** - TensorRT wrappers for all modules
- **`apply_all_tensorrt_optimization.py`** - Apply all TensorRT optimizations
- **`benchmark_all_tensorrt.py`** - Comprehensive benchmarks

### TensorRT Status (4/5 modules working)
- **`tensorrt_optimized/transformer_ultra_dynamic.trt`** - ✅ Transformer (44.3 MB) - WORKING
- **`tensorrt_optimized/prompt_encoder_v4.trt`** - ✅ Prompt encoder (0.1 MB) - WORKING
- **`tensorrt_optimized/memory_encoder_v4.trt`** - ✅ Memory Encoder (3.6 MB) - WORKING
- **`tensorrt_optimized/mask_decoder_v4.trt`** - ✅ Mask Decoder (9.5 MB) - WORKING
- **`detector_backbone.trt`** - ❌ FAILED - Internal TRT Error on SM75 (Titan RTX).

## Attempted Solutions (Detector Backbone)
✅ **Process Isolation:** Extracting weights and building engines in a clean, separate process resolved environment corruption/Myelin crashes.
✅ **RoPE Real Arithmetic:** Patched `vitdet.py` to use real tensors (stacking last dim) instead of complex numbers to fix `aten::view_as_complex` ONNX error.
✅ **Manual Attention:** Replaced `F.scaled_dot_product_attention` in ViT with manual implementation to avoid Opset 18 SDPA export issues.
✅ **Standard LayerNorm:** Replaced `LayerNorm2d` with `Permute -> nn.LayerNorm -> Permute` to map to standard ONNX `LayerNormalization` op.
✅ **Fixed Input Profiles:** Pinned input to 1008x1008 (divisible by 14) to avoid dynamic padding logic tracing issues.
✅ **Workspace Tuning:** Computed max available workspace (24GB) programmatically to avoid overflow or OOM.
❌ **Opset 17 vs 18:** Tried Opset 17 (failed conversion) and 18 (current). Opset 18 is required for modern features.
❌ **FP16/TF32 Control:** Tried disabling FP16/TF32 to avoid BF16 errors on Turing, but encountered internal assertions.

## Current Barrier
The detector backbone builds successfully to ONNX but fails during TensorRT engine build on Titan RTX (SM75).
- **Error:** `Error Code 2: Internal Error (Assertion engine failed. In buildWtsEngine...)`
- **Previous Error:** `Error Code 10: Internal Error (Could not find any implementation for node {ForeignNode...})`
- **Status:** ONNX export works (16 output tensors). TRT Build fails at optimization/engine creation stage.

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
ALWAYS monitor your scripts with this. Don't tell the user to check back when something is over, wait on those yourselves.
```bash
# Busy-wait monitoring (never sleep in a for loop!)
while docker exec sam3-tensorrt ps aux 2>/dev/null | grep -q "python3.*build_all_tensorrt"; do 
  sleep 5
done
echo "✅ Build finished"
tail -100 /tmp/tensorrt_build_v5.log
```
---
We want all optimizable layers in tensorrt. DON‹'t stop until all modules are in tensorrt. Never sleep in a for loop. Always use the polling command.

Never edit this file. Only ask the user if you can edit it if you need to.

Layernorms are supposed to be optimizable in tensorrt. Use latest version of everything to be able to optimize all layers. Opset, onnx version, etc...

To be perfectly clear, we don't want toech.compile only, we wanr actually tensorrt optimization. Never settle for less 

Don't create any .md document to report results or document anything or any summary.

You can't create a hybrid approach between torch.compile and tensorrt
You need to have tensorrt enabled on everything. With work, it' should be compatible with everything. 

You need to account for dynamic shapes without fixing the shapes to a fixed size.
You can replace sam3 original code as long as the inputs and outputs won't change and the logic either whatsoever, for implementation and compatibility purposes.
Use latest torch 2.9.
Use latest version of everything. Layernorm is hard to deal with but it's supposed to be optimizeable with tensorrt and latest version of everything. Look online for how to do it. Don't abandon or fallback.
Available workspace for tensorrt optimization should be the largest one we can use on the machine we're using. It should be computed by the optimization script.
