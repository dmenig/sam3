"""
Baseline: Full torch.compile optimization for all SAM3 modules.

This is the baseline/fallback approach when TensorRT fails.
Uses torch.compile with inductor backend for all modules.
"""

import torch
import sys
import os

sys.path.insert(0, "/workspace/sam3")
sys.path.insert(0, "/workspace/sam3/sam3")

import sam3.model_builder as model_builder

print("="*80)
print("SAM3 Full torch.compile Baseline Optimization")
print("="*80 + "\n")

# Load SAM3
print("Loading SAM3...")
device = torch.device("cuda")
sam3_model = model_builder.build_sam3_video_model(device=device, strict_state_dict_loading=False)
tracker = sam3_model.tracker
print("✓ SAM3 loaded\n")

# Compile all modules with torch.compile
print("Compiling All Modules with torch.compile (inductor, max-autotune)...")
print("-" * 80)

print("[1/4] Compiling transformer encoder...")
tracker.transformer = torch.compile(
    tracker.transformer,
    mode='max-autotune',
    fullgraph=False
)
print("  ✅ Transformer encoder compiled")

print("[2/4] Compiling prompt encoder...")
tracker.sam_prompt_encoder = torch.compile(
    tracker.sam_prompt_encoder,
    mode='max-autotune',
    fullgraph=False
)
print("  ✅ Prompt encoder compiled")

print("[3/4] Compiling memory encoder...")
tracker.maskmem_backbone = torch.compile(
    tracker.maskmem_backbone,
    mode='max-autotune',
    fullgraph=False
)
print("  ✅ Memory encoder compiled")

print("[4/4] Compiling mask decoder...")
tracker.sam_mask_decoder.use_high_res_features = False
tracker.sam_mask_decoder = torch.compile(
    tracker.sam_mask_decoder,
    mode='max-autotune',
    fullgraph=False
)
print("  ✅ Mask decoder compiled")

print()
print("="*80)
print("✅ ALL MODULES COMPILED WITH torch.compile!")
print("="*80)
print("\nBaseline Optimization Summary:")
print("  ✅ Transformer Encoder - torch.compile inductor")
print("  ✅ Prompt Encoder - torch.compile inductor")
print("  ✅ Memory Encoder - torch.compile inductor")
print("  ✅ Mask Decoder - torch.compile inductor")
print("\nExpected Speedup: 1.3-1.5x (baseline)")
print("="*80)

# Warmup
print("\nWarming up compiled modules...")
B, C, H, W, N = 1, 256, 72, 72, 10

# Warmup transformer
src = torch.randn(B, 1024, C, device='cuda')
src_pos = torch.randn(B, 1024, C, device='cuda')
with torch.no_grad():
    _ = tracker.transformer.encoder(src, src_pos)

# Warmup prompt encoder
points = torch.randn(B, N, 2, device='cuda')
point_labels = torch.randint(0, 2, (B, N), device='cuda')
with torch.no_grad():
    _, _ = tracker.sam_prompt_encoder(points=(points, point_labels), boxes=None, masks=None)

# Warmup memory encoder
pix_feat = torch.randn(B, C, H, W, device='cuda')
masks = torch.randn(B, 1, 288, 288, device='cuda')
with torch.no_grad():
    _ = tracker.maskmem_backbone(pix_feat=pix_feat, masks=masks, skip_mask_sigmoid=False)

# Warmup mask decoder
image_embeddings = torch.randn(B, C, H, W, device='cuda')
image_pe = torch.randn(B, C, H, W, device='cuda')
sparse_emb = torch.randn(B, N, C, device='cuda')
dense_emb = torch.randn(B, C, H, W, device='cuda')
with torch.no_grad():
    _, _, _, _ = tracker.sam_mask_decoder(
        image_embeddings=image_embeddings,
        image_pe=image_pe,
        sparse_prompt_embeddings=sparse_emb,
        dense_prompt_embeddings=dense_emb,
        multimask_output=True,
        repeat_image=False,
        high_res_features=None
    )

print("✓ Warmup complete\n")
print("SAM3 model is now fully optimized with torch.compile!")
print("This is the baseline when TensorRT fails.")
print("="*80)

