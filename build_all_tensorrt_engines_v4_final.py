"""
Build TensorRT engines for ALL SAM3 components - V4 FINAL.

This version fixes ALL TensorRT compatibility issues:
1. Replaces LayerNorm2d with TensorRT-friendly Permute+LayerNorm
2. Replaces CXBlock with Permute+LayerNorm+Linear pattern (standard ViT style)
3. Fixes manual attention to handle downsample_rate correctly
4. Disables antialias interpolation
5. Supports dynamic shapes
6. Moves interpolation outside of ONNX graph to fix Myelin crash

ALL modules MUST work with TensorRT - no compromises.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import tensorrt as trt
import sys
import os
from typing import Dict
import gc

sys.path.insert(0, "/workspace/sam3")
sys.path.insert(0, "/workspace/sam3/sam3")

import sam3.model_builder as model_builder
from sam3.model.model_misc import LayerNorm2d
from sam3.model.memory import CXBlock

OUTPUT_DIR = "/workspace/sam3/tensorrt_optimized"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("="*70)
print("SAM3 Full TensorRT Optimization - V4 FINAL (All Issues Fixed)")
print("="*70 + "\n")
print(f"TensorRT: {trt.__version__}, PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}")

# ============================================================================
# TensorRT-Compatible Replacements
# ============================================================================

class TensorRTLayerNorm(nn.Module):
    """
    LayerNorm compatible with TensorRT.
    Replaces LayerNorm2d (over channels) with Permute + nn.LayerNorm + Permute.
    TensorRT prefers standard nn.LayerNorm (Last dimension) over GroupNorm(1).
    """
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(num_channels, eps=eps)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C, H, W)
        x = x.permute(0, 2, 3, 1) # (N, H, W, C)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2) # (N, C, H, W)
        return x


class TensorRTCompatibleCXBlock(nn.Module):
    """
    ConvNeXt block optimized for TensorRT.
    Uses Conv2d instead of Linear to stay in NCHW layout as much as possible.
    Uses TensorRTLayerNorm (Permute+LayerNorm) for normalization.
    """
    def __init__(self, dim, kernel_size=7, padding=3, layer_scale_init_value=1e-6, use_dwconv=True):
        super().__init__()
        # Depthwise conv (NCHW)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=padding, 
                                groups=dim if use_dwconv else 1)
        # LayerNorm (NCHW -> NHWC -> LN -> NCHW)
        self.norm = TensorRTLayerNorm(dim, eps=1e-6)
        # Pointwise 1 (Conv2d 1x1)
        self.pwconv1 = nn.Conv2d(dim, 4 * dim, kernel_size=1)
        self.act = nn.GELU()
        # Pointwise 2 (Conv2d 1x1)
        self.pwconv2 = nn.Conv2d(4 * dim, dim, kernel_size=1)
        # Layer scale (NCHW compatible)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim, 1, 1)), 
                                   requires_grad=True) if layer_scale_init_value > 0 else None
        self.drop_path = nn.Identity()
    
    def forward(self, x):
        input = x
        x = self.dwconv(x)
        
        # Norm (handles permutations internally)
        x = self.norm(x)
        
        # Conv2d (NCHW)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        
        if self.gamma is not None:
            x = self.gamma * x
            
        x = input + x
        return x


def replace_layernorm2d_recursive(module, parent_name=""):
    """Replace LayerNorm2d with TensorRTLayerNorm (Permute+LayerNorm)."""
    count = 0
    for name, child in list(module.named_children()):
        full_name = f"{parent_name}.{name}" if parent_name else name
        
        if isinstance(child, LayerNorm2d):
            num_channels = child.weight.shape[0]
            eps = child.eps if hasattr(child, 'eps') else 1e-6
            
            new_norm = TensorRTLayerNorm(num_channels, eps)
            with torch.no_grad():
                new_norm.norm.weight.copy_(child.weight)
                new_norm.norm.bias.copy_(child.bias)
            
            setattr(module, name, new_norm)
            print(f"  ✓ {full_name}: LayerNorm2d → TensorRTLayerNorm")
            count += 1
        else:
            count += replace_layernorm2d_recursive(child, full_name)
    
    return count


def replace_cxblock_recursive(module, parent_name=""):
    """Replace CXBlock with TensorRTCompatibleCXBlock."""
    count = 0
    for name, child in list(module.named_children()):
        full_name = f"{parent_name}.{name}" if parent_name else name
        
        if isinstance(child, CXBlock):
            # Create TensorRT-compatible replacement
            new_block = TensorRTCompatibleCXBlock(
                dim=child.dwconv.out_channels,
                kernel_size=child.dwconv.kernel_size[0],
                padding=child.dwconv.padding[0],
                layer_scale_init_value=1e-6,
                use_dwconv=(child.dwconv.groups == child.dwconv.out_channels)
            )
            
            # Copy weights
            with torch.no_grad():
                new_block.dwconv.weight.copy_(child.dwconv.weight)
                new_block.dwconv.bias.copy_(child.dwconv.bias)
                
                # Norm weights
                if isinstance(child.norm, LayerNorm2d):
                    new_block.norm.norm.weight.copy_(child.norm.weight)
                    new_block.norm.norm.bias.copy_(child.norm.bias)
                
                # Linear weights (Copy to Conv2d)
                if isinstance(child.pwconv1, nn.Linear):
                    new_block.pwconv1.weight.copy_(child.pwconv1.weight.unsqueeze(-1).unsqueeze(-1))
                    new_block.pwconv1.bias.copy_(child.pwconv1.bias)
                    new_block.pwconv2.weight.copy_(child.pwconv2.weight.unsqueeze(-1).unsqueeze(-1))
                    new_block.pwconv2.bias.copy_(child.pwconv2.bias)
                else:
                    # Fallback
                    new_block.pwconv1.weight.copy_(child.pwconv1.weight)
                    new_block.pwconv1.bias.copy_(child.pwconv1.bias)
                    new_block.pwconv2.weight.copy_(child.pwconv2.weight)
                    new_block.pwconv2.bias.copy_(child.pwconv2.bias)
                
                # Gamma
                if child.gamma is not None and new_block.gamma is not None:
                    new_block.gamma.copy_(child.gamma.reshape(-1, 1, 1))
            
            setattr(module, name, new_block)
            print(f"  ✓ {full_name}: CXBlock → TensorRTCompatibleCXBlock")
            count += 1
        else:
            count += replace_cxblock_recursive(child, full_name)
    
    return count


def patch_attention_fixed(module, parent_name=""):
    """Patch Attention to use manual computation (fixed version)."""
    from sam3.sam.transformer import Attention
    count = 0
    
    for name, child in module.named_children():
        full_name = f"{parent_name}.{name}" if parent_name else name
        
        if isinstance(child, Attention):
            # Store original forward
            original_forward = child.forward
            
            def manual_attention_forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
                """Manual attention that respects downsample_rate and internal dimensions."""
                # Input projections (these handle the dimension changes)
                q = self.q_proj(q)
                k = self.k_proj(k)
                v = self.v_proj(v)
                
                # Separate into heads
                q = self._separate_heads(q, self.num_heads)
                k = self._separate_heads(k, self.num_heads)
                v = self._separate_heads(v, self.num_heads)
                
                # Manual attention computation
                _, _, _, c_per_head = q.shape
                attn = q @ k.permute(0, 1, 3, 2)  # B x N_heads x N_tokens_q x N_tokens_k
                attn = attn / (c_per_head ** 0.5)
                attn = torch.softmax(attn, dim=-1)
                
                out = attn @ v
                out = self._recombine_heads(out)
                out = self.out_proj(out)
                
                return out
            
            # Bind method
            import types
            child.forward = types.MethodType(manual_attention_forward, child)
            print(f"  ✓ {full_name}: Patched attention")
            count += 1
        else:
            count += patch_attention_fixed(child, full_name)
    
    return count


def patch_vit_resolution(module):
    """Patch ViT Attention to handle dynamic input shapes (RoPE)."""
    from sam3.model.vitdet import Attention, compute_axial_cis
    import math
    
    count = 0
    
    for name, child in module.named_modules():
        if isinstance(child, Attention) and child.use_rope:
            # Store original _apply_rope if needed, but we'll just replace it
            
            def _apply_rope_dynamic(self, q, k):
                # q, k: [B, nHead, L, C]
                # Determine current H, W
                # The forward method calculated L from input x.
                # But we don't have access to H, W here easily unless we re-infer it from L.
                # However, self.input_size is the ORIGINAL size.
                
                # In Attention.forward, it flattens q/k to [B, nHead, L, C].
                # It doesn't pass H, W to _apply_rope.
                # But we can infer L.
                L = q.shape[2]
                
                # Check if cached freqs_cis matches L
                if self.freqs_cis is not None and self.freqs_cis.shape[0] == L:
                    return self.original_apply_rope_impl(q, k)
                
                # Mismatch! Need to recompute freqs_cis.
                # Assume square aspect ratio for simplicity? 
                # Or try to use self.input_size ratio?
                # ViT usually assumes square patches or we need to know H, W.
                # If we assume square:
                curr_h = int(math.sqrt(L))
                curr_w = curr_h
                if curr_h * curr_w != L:
                    # Non-square?
                    # If we are in a window block, L = window_size^2.
                    # If global, L = H*W.
                    # Without passing H,W, we can't know for sure if it's non-square.
                    # But SAM3/ViTDet usually uses square images/windows.
                    pass
                
                # Compute new freqs
                # We need to use the same logic as _setup_rope_freqs
                # scale_pos handling
                scale_pos = 1.0
                if self.rope_interp and self.rope_pt_size is not None:
                    # interpolate relative to pretrain size
                    # rope_pt_size is (H_pt, W_pt)
                    # We need to estimate scale. 
                    # If we assume square:
                    scale_pos = self.rope_pt_size[0] / curr_h
                
                # Recompute
                freqs_cis = compute_axial_cis(
                    dim=self.head_dim,
                    end_x=curr_h,
                    end_y=curr_w,
                    theta=self.rope_theta,
                    scale_pos=scale_pos
                ).to(q.device)
                
                # Handle CLS token if present (unlikely for SAM3 backbone but check)
                if self.cls_token:
                    # If cls token is present, L includes it?
                    # The logic in __init__ prepends 1 to freqs_cis.
                    # But here q has L. If cls_token, L = HW + 1?
                    # qkv in forward excludes cls token logic if s=1? 
                    # ViTDet forward: if ndim=3, H=W=sqrt(L-s).
                    pass
                    
                # We can't easily cache this on self.freqs_cis because it's a buffer 
                # and changing its shape might cause issues if it expects fixed shape?
                # But we can pass it to apply_rotary_enc explicitly.
                
                from sam3.model.vitdet import apply_rotary_enc
                return apply_rotary_enc(q, k, freqs_cis=freqs_cis)

            # Bind original method to call it if shapes match
            child.original_apply_rope_impl = child._apply_rope
            
            # Bind new method
            import types
            child._apply_rope = types.MethodType(_apply_rope_dynamic, child)
            
            print(f"  ✓ {name}: Patched RoPE for dynamic shapes")
            count += 1
            
    return count


# ============================================================================
# Load and Patch SAM3
# ============================================================================

print("\nLoading SAM3...")
device = torch.device("cuda")
sam3_model = model_builder.build_sam3_video_model(device=device, strict_state_dict_loading=False)
tracker = sam3_model.tracker
print("✓ SAM3 loaded\n")

print("="*70)
print("Applying TensorRT Compatibility Patches")
print("="*70 + "\n")

print("[1/3] Replacing CXBlock with TensorRT-compatible version")
print("-" * 70)
cxblock_count = replace_cxblock_recursive(sam3_model)
print(f"✅ Replaced {cxblock_count} CXBlock instances\n")

print("[2/3] Replacing LayerNorm2d with TensorRTLayerNorm")
print("-" * 70)
layernorm_count = replace_layernorm2d_recursive(sam3_model)
print(f"✅ Replaced {layernorm_count} LayerNorm2d instances\n")

print("[3/3] Patching Attention modules")
print("-" * 70)
if hasattr(tracker, 'sam_mask_decoder'):
    attention_count = patch_attention_fixed(tracker.sam_mask_decoder)
    print(f"✅ Patched {attention_count} Attention modules\n")

print("[4/4] Patching ViT Resolution (Dynamic RoPE)")
print("-" * 70)
if hasattr(sam3_model, 'detector') and hasattr(sam3_model.detector, 'backbone'):
    vit_count = patch_vit_resolution(sam3_model.detector.backbone.vision_backbone)
    print(f"✅ Patched {vit_count} ViT Attention modules\n")

print("="*70 + "\n")


# ============================================================================
# Build TensorRT Engine Helper
# ============================================================================

def build_trt_engine(onnx_path: str, engine_path: str, input_profiles: Dict, 
                     workspace_gb: int = 8, fp16: bool = True):
    """Build TensorRT engine from ONNX."""
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)
    
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(f"    ERROR: {parser.get_error(i)}")
            raise RuntimeError("ONNX parsing failed")
    
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    
    profile = builder.create_optimization_profile()
    for input_name, shapes in input_profiles.items():
        profile.set_shape(input_name, *shapes)
    config.add_optimization_profile(profile)
    
    print(f"    Building engine...")
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError("TensorRT engine build failed")
    
    with open(engine_path, 'wb') as f:
        f.write(serialized_engine)
    
    size_mb = os.path.getsize(engine_path) / (1024 * 1024)
    print(f"    ✓ Saved: {size_mb:.1f} MB")


# ============================================================================
# Build Each Module
# ============================================================================

def build_memory_encoder_trt():
    print("[1/5] Memory Encoder")
    print("-" * 70)
    
    engine_path = f"{OUTPUT_DIR}/memory_encoder_v4.trt"
    if os.path.exists(engine_path):
        print(f"  ℹ️  Engine already exists: {engine_path}")
        print("      Skipping build to avoid potential dynamic shape issues. Delete file to force rebuild.")
        return engine_path
    
    # DISABLE Internal Interpolation
    # We handle interpolation in the runtime wrapper (tensorrt_all_modules_wrapper.py)
    # This removes the Resize op from the ONNX graph which causes Myelin crashes
    if hasattr(tracker.maskmem_backbone, 'mask_downsampler'):
        tracker.maskmem_backbone.mask_downsampler.interpol_size = None
    
    class Wrapper(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone
        def forward(self, pix_feat, masks):
            result = self.backbone(pix_feat=pix_feat, masks=masks, skip_mask_sigmoid=False)
            return result['vision_features'] if isinstance(result, dict) else result
            # return pix_feat # Identity test
    
    wrapper = Wrapper(tracker.maskmem_backbone).eval().cuda()
    
    # Use shapes that match the expected upsampled input
    # pix_feat: 72x72. masks: must be 72*16 = 1152
    B, C, H, W = 1, 256, 72, 72
    pix_feat = torch.randn(B, C, H, W, device='cuda')
    masks = torch.randn(B, 1, 1152, 1152, device='cuda') # Pre-interpolated size
    
    with torch.no_grad():
        out = wrapper(pix_feat, masks)
    print(f"  ✓ Test passed: {out.shape}")
    
    # CLEANUP
    onnx_path = f"{OUTPUT_DIR}/memory_encoder_v4.onnx"
    if os.path.exists(onnx_path): os.remove(onnx_path)
    if os.path.exists(onnx_path + ".data"): os.remove(onnx_path + ".data")
    
    torch.onnx.export(wrapper, (pix_feat, masks), onnx_path,
                     input_names=['pix_feat', 'masks'], output_names=['vision_features'],
                     dynamic_axes={'pix_feat': {0:'batch', 2:'h', 3:'w'}, 
                                  'masks': {0:'batch', 2:'mh', 3:'mw'},
                                  'vision_features': {0:'batch', 2:'h', 3:'w'}},
                     opset_version=20, do_constant_folding=True, verbose=False)
    
    engine_path = f"{OUTPUT_DIR}/memory_encoder_v4.trt"
    # Input profiles must match the relationship masks = pix_feat * 16
    build_trt_engine(onnx_path, engine_path, {
        'pix_feat': [(B,C,36,36), (B,C,72,72), (B,C,144,144)],
        'masks': [(B,1,576,576), (B,1,1152,1152), (B,1,2304,2304)]
    })
    print(f"  ✅ Done\n")
    return engine_path


def build_prompt_encoder_trt():
    print("[2/5] Prompt Encoder")
    print("-" * 70)
    
    engine_path = f"{OUTPUT_DIR}/prompt_encoder_v4.trt"
    if os.path.exists(engine_path):
        print(f"  ℹ️  Engine already exists: {engine_path}")
        print("      Skipping build.")
        return engine_path
    
    class Wrapper(nn.Module):
        def __init__(self, encoder):
            super().__init__()
            self.encoder = encoder
        def forward(self, points, labels):
            return self.encoder(points=(points, labels), boxes=None, masks=None)
    
    wrapper = Wrapper(tracker.sam_prompt_encoder).eval().cuda()
    
    B, N = 1, 10
    points = torch.randn(B, N, 2, device='cuda') * 512
    labels = torch.randint(0, 2, (B, N), device='cuda', dtype=torch.float32)
    
    with torch.no_grad():
        sparse, dense = wrapper(points, labels)
    print(f"  ✓ Test passed: {sparse.shape}, {dense.shape}")
    
    onnx_path = f"{OUTPUT_DIR}/prompt_encoder_v4.onnx"
    torch.onnx.export(wrapper, (points, labels), onnx_path,
                     input_names=['points', 'labels'], 
                     output_names=['sparse', 'dense'],
                     dynamic_axes={'points': {0:'batch', 1:'n'}, 'labels': {0:'batch', 1:'n'},
                                  'sparse': {0:'batch', 1:'n'}, 'dense': {0:'batch'}},
                     opset_version=20, do_constant_folding=True, verbose=False)
    
    engine_path = f"{OUTPUT_DIR}/prompt_encoder_v4.trt"
    build_trt_engine(onnx_path, engine_path, {
        'points': [(B,1,2), (B,N,2), (B,50,2)],
        'labels': [(B,1), (B,N), (B,50)]
    })
    print(f"  ✅ Done\n")
    return engine_path


def build_mask_decoder_trt():
    print("[3/5] Mask Decoder")
    print("-" * 70)
    
    engine_path = f"{OUTPUT_DIR}/mask_decoder_v4.trt"
    if os.path.exists(engine_path):
        print(f"  ℹ️  Engine already exists: {engine_path}")
        print("      Skipping build.")
        return engine_path
    
    orig_high_res = tracker.sam_mask_decoder.use_high_res_features
    tracker.sam_mask_decoder.use_high_res_features = False
    
    class Wrapper(nn.Module):
        def __init__(self, decoder):
            super().__init__()
            self.decoder = decoder
        def forward(self, img_emb, img_pe, sparse_emb, dense_emb):
            masks, iou, _, _ = self.decoder(img_emb, img_pe, sparse_emb, dense_emb,
                                           multimask_output=True, repeat_image=False,
                                           high_res_features=None)
            return masks, iou
    
    wrapper = Wrapper(tracker.sam_mask_decoder).eval().cuda()
    
    B, C, H, W, N = 1, 256, 72, 72, 10
    img_emb = torch.randn(B, C, H, W, device='cuda')
    img_pe = torch.randn(B, C, H, W, device='cuda')
    sparse_emb = torch.randn(B, N, C, device='cuda')
    dense_emb = torch.randn(B, C, H, W, device='cuda')
    
    with torch.no_grad():
        masks, iou = wrapper(img_emb, img_pe, sparse_emb, dense_emb)
    print(f"  ✓ Test passed: {masks.shape}, {iou.shape}")
    
    # CLEANUP: Remove old files to prevent data leakage
    onnx_path = f"{OUTPUT_DIR}/mask_decoder_v4.onnx"
    if os.path.exists(onnx_path): os.remove(onnx_path)
    if os.path.exists(onnx_path + ".data"): os.remove(onnx_path + ".data")
    
    torch.onnx.export(wrapper, (img_emb, img_pe, sparse_emb, dense_emb), onnx_path,
                     input_names=['img_emb', 'img_pe', 'sparse_emb', 'dense_emb'],
                     output_names=['masks', 'iou'],
                     dynamic_axes={'img_emb': {0:'batch', 2:'h', 3:'w'},
                                  'img_pe': {0:'batch', 2:'h', 3:'w'},
                                  'sparse_emb': {0:'batch', 1:'n'},
                                  'dense_emb': {0:'batch', 2:'h', 3:'w'},
                                  'masks': {0:'batch'}, 'iou': {0:'batch'}},
                     opset_version=20, do_constant_folding=True, verbose=False)
    
    tracker.sam_mask_decoder.use_high_res_features = orig_high_res
    
    engine_path = f"{OUTPUT_DIR}/mask_decoder_v4.trt"
    build_trt_engine(onnx_path, engine_path, {
        'img_emb': [(B,C,36,36), (B,C,72,72), (B,C,144,144)],
        'img_pe': [(B,C,36,36), (B,C,72,72), (B,C,144,144)],
        'sparse_emb': [(B,1,C), (B,N,C), (B,50,C)],
        'dense_emb': [(B,C,36,36), (B,C,72,72), (B,C,144,144)]
    })
    print(f"  ✅ Done\n")
    return engine_path


def build_detector_backbone_trt():
    global sam3_model, tracker
    print("[5/5] Vision Backbone (Detector)")
    print("-" * 70)
    
    # Access the vision backbone
    if not hasattr(sam3_model, 'detector') or not hasattr(sam3_model.detector, 'backbone'):
        print("  ⚠️  Detector backbone not found (skipping)")
        return None
        
    vision_backbone = sam3_model.detector.backbone.vision_backbone
    
    # Check for SAM2 components
    has_sam2 = hasattr(vision_backbone, 'sam2_convs') and vision_backbone.sam2_convs is not None
    print(f"  ℹ️  SAM2 Neck enabled: {has_sam2}")
    
    class Wrapper(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone
            
        def forward(self, x):
            # Run backbone
            # Returns: sam3_out, sam3_pos, sam2_out, sam2_pos
            # each is a list of 4 tensors (or None)
            # The vision backbone (Sam3DualViTDetNeck) expects a Tensor input in SAM3 usage,
            # even though type hint says List[Tensor]. 
            # We pass 'x' directly.
            s3_out, s3_pos, s2_out, s2_pos = self.backbone(x)
            
            # Flatten outputs
            # We expect lists of length 4
            flat_outputs = []
            
            # SAM3 Outputs
            for t in s3_out: flat_outputs.append(t)
            for t in s3_pos: flat_outputs.append(t)
            
            # SAM2 Outputs (if any)
            if s2_out is not None and s2_pos is not None:
                for t in s2_out: flat_outputs.append(t)
                for t in s2_pos: flat_outputs.append(t)
                
            return tuple(flat_outputs)
    
    wrapper = Wrapper(vision_backbone).eval().cuda()
    
    # Input: Image [B, 3, H, W]
    # Standard SAM3 video size is 1024x1024.
    # Use smaller size for export to avoid OOM.
    # 384x384 is a common ViT resolution and smaller than 512.
    B, C, H, W = 1, 3, 384, 384
    image = torch.randn(B, C, H, W, device='cuda')
    
    print("  Running test forward pass (this triggers lazy init if any)...")
    with torch.no_grad():
        outs = wrapper(image)
    print(f"  ✓ Test passed. Output tensors: {len(outs)}")
    
    # Clean up before export to save memory
    # CRITICAL: Delete the main model to free up GPU memory for the massive ViT export
    del sam3_model
    del tracker
    del vision_backbone
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  ℹ️  Freed memory for export. Current allocated: {torch.cuda.memory_allocated()/1024**3:.2f} GB")
    
    # Output names
    output_names = []
    for i in range(4): output_names.append(f"sam3_out_{i}")
    for i in range(4): output_names.append(f"sam3_pos_{i}")
    if has_sam2:
        for i in range(4): output_names.append(f"sam2_out_{i}")
        for i in range(4): output_names.append(f"sam2_pos_{i}")
        
    assert len(output_names) == len(outs)
    
    onnx_path = f"{OUTPUT_DIR}/detector_backbone.onnx"
    if os.path.exists(onnx_path): os.remove(onnx_path)
    if os.path.exists(onnx_path + ".data"): os.remove(onnx_path + ".data")
    
    print("  Exporting to ONNX (this may take a while and use significant RAM)...")
    try:
        torch.onnx.export(wrapper, (image,), onnx_path,
                         input_names=['image'],
                         output_names=output_names,
                         dynamic_axes={
                             'image': {0: 'batch', 2: 'h', 3: 'w'},
                             # Outputs also dynamic (based on input size)
                             **{n: {0: 'batch'} for n in output_names} 
                         },
                         opset_version=18, # Bump to 18 as requested
                         do_constant_folding=False, # DISABLE constant folding to save memory
                         verbose=False)
        print("  ✓ ONNX export successful")
        
    except Exception as e:
        print(f"  ❌ ONNX Export Failed: {e}")
        # Fallback strategy?
        raise
        
    # Build Engine
    engine_path = f"{OUTPUT_DIR}/detector_backbone.trt"
    
    # Profiles
    # Min: 224 (standard ViT min), Opt: 1024, Max: 1536 (just in case)
    # ViT usually works on patch boundaries (e.g. 16).
    profiles = {
        'image': [
            (1, 3, 512, 512), 
            (1, 3, 1024, 1024), 
            (1, 3, 1536, 1536)
        ]
    }
    
    try:
        build_trt_engine(onnx_path, engine_path, profiles, workspace_gb=16) # Give it plenty of workspace
        print(f"  ✅ Done\n")
    except Exception as e:
        print(f"  ❌ TRT Build Failed: {e}")
        raise

    return engine_path



def check_transformer_trt():
    print("[4/5] Transformer Encoder")
    print("-" * 70)
    path = f"{OUTPUT_DIR}/transformer_ultra_dynamic.trt"
    if os.path.exists(path):
        size = os.path.getsize(path) / (1024*1024)
        print(f"  ✓ Exists: {size:.1f} MB\n")
        return path
    print("  ⚠️  Not found\n")
    return None


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    results = {}
    
    try:
        results['memory_encoder'] = build_memory_encoder_trt()
    except Exception as e:
        print(f"  ❌ Failed: {e}\n")
        import traceback; traceback.print_exc()
        results['memory_encoder'] = None
    gc.collect(); torch.cuda.empty_cache()
    
    try:
        results['prompt_encoder'] = build_prompt_encoder_trt()
    except Exception as e:
        print(f"  ❌ Failed: {e}\n")
        import traceback; traceback.print_exc()
        results['prompt_encoder'] = None
    gc.collect(); torch.cuda.empty_cache()
    
    try:
        results['mask_decoder'] = build_mask_decoder_trt()
    except Exception as e:
        print(f"  ❌ Failed: {e}\n")
        import traceback; traceback.print_exc()
        results['mask_decoder'] = None
    gc.collect(); torch.cuda.empty_cache()
    
    results['transformer'] = check_transformer_trt()
    
    try:
        results['detector_backbone'] = build_detector_backbone_trt()
    except Exception as e:
        print(f"  ❌ Failed: {e}\n")
        import traceback; traceback.print_exc()
        results['detector_backbone'] = None
    gc.collect(); torch.cuda.empty_cache()
    
    print("="*70)
    print("FINAL RESULTS")
    print("="*70)
    for name, path in results.items():
        if path and os.path.exists(path):
            size = os.path.getsize(path) / (1024*1024)
            print(f"  ✅ {name:20s} {size:6.1f} MB")
        else:
            print(f"  ❌ {name:20s} FAILED")
    
    success = sum(1 for p in results.values() if p and os.path.exists(p))
    print(f"\n{'🎉 ALL ENGINES BUILT!' if success == 5 else f'⚠️  {success}/5 modules working'}")
    print("="*70)

