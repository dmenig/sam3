"""
Rebuild TensorRT engine with VERY LARGE optimization profiles to handle SAM3's memory growth.
The key is to make the optimization profiles large enough for the entire video.
"""

import torch
import torch.nn as nn
import numpy as np
import tensorrt as trt
import sys
import os

sys.path.insert(0, "/workspace/sam3")
sys.path.insert(0, "/workspace/sam3/sam3")

# Ensure we use the modified source code
import sam3.model_builder as model_builder
from sam3.sam.rope import compute_axial_cis

print("Loading SAM3...")
device = torch.device("cuda")
# Use strict=False to allow new buffer names that aren't in the checkpoint
sam3_model = model_builder.build_sam3_video_model(device=device, strict_state_dict_loading=False)
predictor = sam3_model.tracker
print("✓ SAM3 loaded\n")

# Patch ALL RoPE instances to use use_rope_real=True (required for TensorRT)
print("Patching RoPE to use real numbers (no complex support in TRT)...")
def patch_rope_to_real(module):
    patched = 0
    for name, child in module.named_modules():
        if hasattr(child, 'freqs_cis_real') and hasattr(child, 'use_rope_real'):
            child.use_rope_real = True
            
            # RESIZE buffer to be large enough for max sequence length
            # Use 256x256 grid = 65536 tokens (way more than we'll ever need)
            max_seq_len = 65536
            dim_edge = 256  # 256x256 = 65536
            
            # Recompute frequencies at max size
            device = child.freqs_cis_real.device
            
            if hasattr(child, 'compute_cis'):
                # compute_cis returns (real, imag) tuple
                freqs_real, freqs_imag = child.compute_cis(end_x=dim_edge, end_y=dim_edge, device=device)
                
                # Update buffers - delete old ones first to avoid KeyError
                delattr(child, 'freqs_cis_real')
                delattr(child, 'freqs_cis_imag')
                    
                child.register_buffer("freqs_cis_real", freqs_real)
                child.register_buffer("freqs_cis_imag", freqs_imag)
                
                # Disable freqs_cis to ensure no accidental usage
                child.freqs_cis = None
                
                print(f"  ✓ Patched {name}: freqs_cis shape = {freqs_real.shape}")
                
            patched += 1
    return patched

count = patch_rope_to_real(predictor)
print(f"✓ Patched {count} RoPE instances to use real numbers\n")

# Wrapper for the transformer encoder
class TransformerEncoderWrapper(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
    
    def forward(self, src, src_pos, prompt, prompt_pos):
        # The encoder handles dynamic RoPE computation internally now
        # Explicitly set RoPE frequencies for key padding mask to None as it is not used in inference
        # but might be expected by some layers if we don't pass it.
        # Actually, the encoder expects src_key_padding_mask.
        
        # Important: Since we modified compute_axial_cis to return (real, imag),
        # we need to ensure that any internal calls that expect a single tensor are handled.
        # But we modified RoPEAttention to handle the tuple.
        
        return self.encoder(
            src=src,
            src_pos=src_pos,
            prompt=prompt,
            prompt_pos=prompt_pos,
            src_key_padding_mask=None
        )["memory"]

wrapper = TransformerEncoderWrapper(predictor.transformer.encoder).eval().cuda()

# Create example inputs with VERY CONSERVATIVE shapes for the optimization profile
# Based on typical SAM3 usage, src stays ~5184 but prompt can grow to 100K+ tokens
min_src_tokens = 1024
opt_src_tokens = 5184   # 72x72
max_src_tokens = 20736  # 144x144

min_prompt_tokens = 4
opt_prompt_tokens = 8192    # Conservative
max_prompt_tokens = 131072  # Very large - 128K tokens

hidden_dim = 256
mem_dim = 64
batch_size = 1

print(f"Optimization profile:")
print(f"  src tokens: {min_src_tokens} -> {opt_src_tokens} -> {max_src_tokens}")
print(f"  prompt tokens: {min_prompt_tokens} -> {opt_prompt_tokens} -> {max_prompt_tokens}")
print()

# Create dummy inputs at OPT size for ONNX export
src = torch.randn(opt_src_tokens, batch_size, hidden_dim, dtype=torch.float32, device='cuda')
src_pos = torch.randn(opt_src_tokens, batch_size, hidden_dim, dtype=torch.float32, device='cuda')
prompt = torch.randn(opt_prompt_tokens, batch_size, mem_dim, dtype=torch.float32, device='cuda')
prompt_pos = torch.randn(opt_prompt_tokens, batch_size, mem_dim, dtype=torch.float32, device='cuda')

# Warmup
print("Running warmup...")
with torch.no_grad():
    _ = wrapper(src, src_pos, prompt, prompt_pos)
print("✓ Warmup complete\n")

# Export to ONNX with dynamic axes
print("Exporting to ONNX with dynamic axes...")
onnx_path = "/workspace/sam3/tensorrt_optimized/transformer_ultra_dynamic.onnx"

# Create directory if not exists
os.makedirs(os.path.dirname(onnx_path), exist_ok=True)

torch.onnx.export(
    wrapper,
    (src, src_pos, prompt, prompt_pos),
    onnx_path,
    input_names=['src', 'src_pos', 'prompt', 'prompt_pos'],
    output_names=['output'],
    dynamic_axes={
        'src': {0: 'src_seq'},
        'src_pos': {0: 'src_seq'},
        'prompt': {0: 'prompt_seq'},
        'prompt_pos': {0: 'prompt_seq'},
        'output': {0: 'output_seq'}
    },
    opset_version=18, # Force opset 18 to see if it fixes Slice on Constant issues
    do_constant_folding=True,
    verbose=False
)
print(f"✓ ONNX exported to {onnx_path}\n")

# Build TensorRT engine with ULTRA LARGE profiles
print("Building TensorRT engine with ULTRA LARGE optimization profiles...")
print("This will take several minutes...\n")

TRT_LOGGER = trt.Logger(trt.Logger.INFO)
builder = trt.Builder(TRT_LOGGER)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, TRT_LOGGER)

# Parse ONNX
# Use parse_from_file to handle external data automatically
if not parser.parse_from_file(onnx_path):
    for error in range(parser.num_errors):
        print(parser.get_error(error))
    raise RuntimeError("Failed to parse ONNX")

# with open(onnx_path, 'rb') as f:
#    if not parser.parse(f.read()):
#        for error in range(parser.num_errors):
#            print(parser.get_error(error))
#        raise RuntimeError("Failed to parse ONNX")

print("✓ ONNX parsed\n")

# Configure builder
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 16 * (1 << 30))  # 16GB workspace
config.set_flag(trt.BuilderFlag.FP16)  # Enable FP16 for best performance

# Set optimization profiles
profile = builder.create_optimization_profile()

# src and src_pos
profile.set_shape('src', 
    (min_src_tokens, batch_size, hidden_dim),
    (opt_src_tokens, batch_size, hidden_dim),
    (max_src_tokens, batch_size, hidden_dim))
profile.set_shape('src_pos',
    (min_src_tokens, batch_size, hidden_dim),
    (opt_src_tokens, batch_size, hidden_dim),
    (max_src_tokens, batch_size, hidden_dim))

# prompt and prompt_pos - VERY LARGE MAX
profile.set_shape('prompt',
    (min_prompt_tokens, batch_size, mem_dim),
    (opt_prompt_tokens, batch_size, mem_dim),
    (max_prompt_tokens, batch_size, mem_dim))
profile.set_shape('prompt_pos',
    (min_prompt_tokens, batch_size, mem_dim),
    (opt_prompt_tokens, batch_size, mem_dim),
    (max_prompt_tokens, batch_size, mem_dim))

config.add_optimization_profile(profile)

print("Building engine (this will take 5-10 minutes)...")
serialized_engine = builder.build_serialized_network(network, config)

if serialized_engine is None:
    # Check for errors if build failed
    print("\nError: Serialized engine is None.")
    # Unfortunately TensorRT python API doesn't always expose builder errors easily,
    # but we can check if the network is valid or try to get logger errors.
    # If we used an error recorder, we could see them.
    # Since we are using TRT_LOGGER with INFO severity, errors should have been printed to stdout/stderr.
    raise RuntimeError("Failed to build TensorRT engine. Check the logs above for specific TensorRT errors.")

engine_path = "/workspace/sam3/tensorrt_optimized/transformer_ultra_dynamic.trt"
with open(engine_path, 'wb') as f:
    f.write(serialized_engine)

print(f"\n✓ TensorRT engine saved to {engine_path}")
print("\n" + "="*60)
print("SUCCESS: Ultra-dynamic TensorRT engine built")
print("="*60)
print(f"Supports:")
print(f"  - src: {min_src_tokens} to {max_src_tokens} tokens")
print(f"  - prompt: {min_prompt_tokens} to {max_prompt_tokens} tokens")
print("="*60)
