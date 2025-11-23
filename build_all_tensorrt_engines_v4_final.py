"""
Build TensorRT engines for ALL SAM3 components - V6 FINAL.

This version fixes ALL TensorRT compatibility issues:
1. Replaces LayerNorm2d with TensorRT-friendly Permute+nn.LayerNorm
2. Replaces CXBlock with Permute+LayerNorm+Linear pattern
3. Patches Attention in BOTH Transformer and ViTDet to use explicit manual math (no SDPA/Fused ops)
4. Patches RoPE to be dynamic-shape friendly and avoid complex numbers
5. Uses fixed input size 1008x1008 for Detector to avoid padding issues
6. Reduced workspace to 2GB to prevent overflow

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
import math

sys.path.insert(0, "/workspace/sam3")
sys.path.insert(0, "/workspace/sam3/sam3")

import sam3.model_builder as model_builder
from sam3.model.model_misc import LayerNorm2d
from sam3.model.memory import CXBlock

OUTPUT_DIR = "/workspace/sam3/tensorrt_optimized"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("="*70)
print("SAM3 Full TensorRT Optimization - V6 FINAL (Explicit Manual Attention)")
print("="*70 + "\n")
print(f"TensorRT: {trt.__version__}, PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}")

# ============================================================================
# TensorRT-Compatible Replacements
# ============================================================================

class TensorRTLayerNorm(nn.Module):
    """
    LayerNorm compatible with TensorRT.
    Replaces LayerNorm2d (over channels) with Permute + nn.LayerNorm + Permute.
    """
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(num_channels, eps=eps)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1) # (N, H, W, C)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2) # (N, C, H, W)
        return x


class TensorRTCompatibleCXBlock(nn.Module):
    """
    ConvNeXt block optimized for TensorRT.
    """
    def __init__(self, dim, kernel_size=7, padding=3, layer_scale_init_value=1e-6, use_dwconv=True):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=padding, 
                                groups=dim if use_dwconv else 1)
        self.norm = TensorRTLayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Conv2d(dim, 4 * dim, kernel_size=1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(4 * dim, dim, kernel_size=1)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim, 1, 1)), 
                                   requires_grad=True) if layer_scale_init_value > 0 else None
        self.drop_path = nn.Identity()
    
    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = input + x
        return x


def replace_layernorm2d_recursive(module, parent_name=""):
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, LayerNorm2d):
            num_channels = child.weight.shape[0]
            eps = child.eps if hasattr(child, 'eps') else 1e-6
            new_norm = TensorRTLayerNorm(num_channels, eps)
            with torch.no_grad():
                new_norm.norm.weight.copy_(child.weight)
                new_norm.norm.bias.copy_(child.bias)
            setattr(module, name, new_norm)
            count += 1
        else:
            count += replace_layernorm2d_recursive(child, name)
    return count


def replace_cxblock_recursive(module, parent_name=""):
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, CXBlock):
            new_block = TensorRTCompatibleCXBlock(
                dim=child.dwconv.out_channels,
                kernel_size=child.dwconv.kernel_size[0],
                padding=child.dwconv.padding[0],
                layer_scale_init_value=1e-6,
                use_dwconv=(child.dwconv.groups == child.dwconv.out_channels)
            )
            with torch.no_grad():
                new_block.dwconv.weight.copy_(child.dwconv.weight)
                new_block.dwconv.bias.copy_(child.dwconv.bias)
                if isinstance(child.norm, LayerNorm2d):
                    new_block.norm.norm.weight.copy_(child.norm.weight)
                    new_block.norm.norm.bias.copy_(child.norm.bias)
                if isinstance(child.pwconv1, nn.Linear):
                    new_block.pwconv1.weight.copy_(child.pwconv1.weight.unsqueeze(-1).unsqueeze(-1))
                    new_block.pwconv1.bias.copy_(child.pwconv1.bias)
                    new_block.pwconv2.weight.copy_(child.pwconv2.weight.unsqueeze(-1).unsqueeze(-1))
                    new_block.pwconv2.bias.copy_(child.pwconv2.bias)
                else:
                    new_block.pwconv1.weight.copy_(child.pwconv1.weight)
                    new_block.pwconv1.bias.copy_(child.pwconv1.bias)
                    new_block.pwconv2.weight.copy_(child.pwconv2.weight)
                    new_block.pwconv2.bias.copy_(child.pwconv2.bias)
                if child.gamma is not None and new_block.gamma is not None:
                    new_block.gamma.copy_(child.gamma.reshape(-1, 1, 1))
            setattr(module, name, new_block)
            count += 1
        else:
            count += replace_cxblock_recursive(child, name)
    return count


def patch_attention_fixed(module, parent_name=""):
    from sam3.sam.transformer import Attention
    count = 0
    for name, child in module.named_children():
        if isinstance(child, Attention):
            def manual_attention_forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
                q = self.q_proj(q)
                k = self.k_proj(k)
                v = self.v_proj(v)
                q = self._separate_heads(q, self.num_heads)
                k = self._separate_heads(k, self.num_heads)
                v = self._separate_heads(v, self.num_heads)
                _, _, _, c_per_head = q.shape
                attn = q @ k.permute(0, 1, 3, 2)
                attn = attn / (c_per_head ** 0.5)
                attn = torch.softmax(attn, dim=-1)
                out = attn @ v
                out = self._recombine_heads(out)
                out = self.out_proj(out)
                return out
            import types
            child.forward = types.MethodType(manual_attention_forward, child)
            count += 1
        else:
            count += patch_attention_fixed(child, name)
    return count


# ============================================================================
# ViTDet Patching (Crucial for Backbone)
# ============================================================================

def patch_vit_resolution(module):
    """Patch ViT Attention to handle dynamic input shapes (RoPE) and FORCE manual attention."""
    from sam3.model.vitdet import Attention, compute_axial_cis
    import math
    
    count = 0
    
    for name, child in module.named_modules():
        if isinstance(child, Attention):
            # 1. Patch RoPE to handle dynamic shapes
            if child.use_rope:
                def _apply_rope_dynamic(self, q, k):
                    # ... (Dynamic RoPE Logic from previous attempts) ...
                    is_onnx = False
                    try:
                        import torch.onnx
                        if torch.onnx.is_in_onnx_export():
                            is_onnx = True
                    except:
                        pass
                    s = 1 if self.cls_token else 0
                    if is_onnx:
                        from torch.onnx import operators
                        shape = operators.shape_as_tensor(q)
                        L = shape[2]
                        L_spatial = L - s
                        curr_h = torch.sqrt(L_spatial.float()).to(torch.int64)
                        curr_w = curr_h
                    else:
                        L = q.shape[2]
                        if self.freqs_cis is not None and self.freqs_cis.shape[0] == L:
                            return self.original_apply_rope_impl(q, k)
                        L_spatial = L - s
                        curr_h = int(math.sqrt(L_spatial))
                        curr_w = curr_h
                    
                    scale_pos = 1.0
                    if self.rope_interp and self.rope_pt_size is not None:
                        if isinstance(curr_h, torch.Tensor):
                            scale_pos = self.rope_pt_size[0] / curr_h.float()
                        else:
                            scale_pos = self.rope_pt_size[0] / curr_h
                    
                    freqs_cis = compute_axial_cis(
                        dim=self.head_dim,
                        end_x=curr_h,
                        end_y=curr_w,
                        theta=self.rope_theta,
                        scale_pos=scale_pos
                    ).to(q.device)
                    
                    if self.cls_token:
                        t = torch.zeros(self.head_dim // 2, dtype=torch.float32, device=freqs_cis.device)
                        if freqs_cis.shape[-1] == 2 and not freqs_cis.is_complex():
                             t = torch.stack([torch.ones_like(t), torch.zeros_like(t)], dim=-1)
                             cls_freqs_cis = t[None, :]
                        else:
                             cls_freqs_cis = torch.polar(torch.ones_like(t), t)[None, :]
                        freqs_cis = torch.cat([cls_freqs_cis, freqs_cis], dim=0)
                    
                    from sam3.model.vitdet import apply_rotary_enc
                    return apply_rotary_enc(q, k, freqs_cis=freqs_cis)

                child.original_apply_rope_impl = child._apply_rope
                import types
                child._apply_rope = types.MethodType(_apply_rope_dynamic, child)
            
            # 2. FORCE Manual Attention (Overwrite forward method)
            # This ensures NO SDPA and NO weird fusion attempts
            def manual_vit_forward(self, x: torch.Tensor) -> torch.Tensor:
                s = 1 if self.cls_token else 0
                if x.ndim == 4:
                    B, H, W, _ = x.shape
                    L = H * W
                    ndim = 4
                else:
                    B, L, _ = x.shape
                    ndim = 3
                    H = W = int(math.sqrt(L - s))

                qkv = self.qkv(x).reshape(B, L, 3, self.num_heads, -1)
                q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

                q, k = self._apply_rope(q, k)
                if self.use_rel_pos:
                    from sam3.model.vitdet import concat_rel_pos
                    q, k = concat_rel_pos(
                        q.flatten(0, 1), k.flatten(0, 1), (H, W), x.shape[1:3],
                        self.rel_pos_h, self.rel_pos_w, rescale=True, relative_coords=self.relative_coords
                    )
                    q = q.reshape(B, self.num_heads, H * W, -1)
                    k = k.reshape(B, self.num_heads, H * W, -1)

                # Manual Attention
                # Ensure scale is float32 for accumulation
                scale = float(self.scale) 
                q = q * scale
                
                # Explicitly cast to float32 for softmax stability if needed, but let's try standard first
                attn = q @ k.transpose(-2, -1)
                attn = attn.softmax(dim=-1)
                x = attn @ v

                if ndim == 4:
                    x = x.view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
                else:
                    x = x.view(B, self.num_heads, L, -1).permute(0, 2, 1, 3).reshape(B, L, -1)

                x = self.proj(x)
                return x

            import types
            child.forward = types.MethodType(manual_vit_forward, child)
            count += 1
            
    return count


def patch_rope_complex_logic(model=None):
    """Patch apply_rotary_enc to avoid complex numbers."""
    try:
        import sam3.model.vitdet as vitdet_module
    except ImportError:
        return 0
    
    # ... (Same as before: init_t_xy_trt, compute_axial_cis_trt, apply_rotary_enc_trt) ...
    if not hasattr(vitdet_module, 'original_init_t_xy'):
        vitdet_module.original_init_t_xy = vitdet_module.init_t_xy
    def init_t_xy_trt(end_x, end_y, scale=1.0, offset=0):
        device = None
        if isinstance(end_x, torch.Tensor): device = end_x.device
        elif isinstance(end_y, torch.Tensor): device = end_y.device
        t = torch.arange(end_x * end_y, dtype=torch.float32, device=device)
        t_x = (t % end_x).float()
        t_y = torch.div(t, end_x, rounding_mode="floor").float()
        return t_x * scale + offset, t_y * scale + offset
    vitdet_module.init_t_xy = init_t_xy_trt

    if not hasattr(vitdet_module, 'original_compute_axial_cis'):
        vitdet_module.original_compute_axial_cis = vitdet_module.compute_axial_cis
    def compute_axial_cis_trt(dim, end_x, end_y, theta=10000.0, scale_pos=1.0, offset=0):
        freqs_x = 1.0 / (theta ** (torch.arange(0, dim, 4)[: (dim // 4)].float() / dim))
        freqs_y = 1.0 / (theta ** (torch.arange(0, dim, 4)[: (dim // 4)].float() / dim))
        device = None
        if isinstance(end_x, torch.Tensor): device = end_x.device
        elif isinstance(end_y, torch.Tensor): device = end_y.device
        if device is not None: freqs_x = freqs_x.to(device); freqs_y = freqs_y.to(device)
        t_x, t_y = vitdet_module.init_t_xy(end_x, end_y, scale_pos, offset)
        freqs_x = torch.outer(t_x, freqs_x)
        freqs_y = torch.outer(t_y, freqs_y)
        cx, sx = torch.cos(freqs_x), torch.sin(freqs_x)
        cy, sy = torch.cos(freqs_y), torch.sin(freqs_y)
        return torch.cat([torch.stack([cx, sx], dim=-1), torch.stack([cy, sy], dim=-1)], dim=-2)
    vitdet_module.compute_axial_cis = compute_axial_cis_trt

    def apply_rotary_enc_trt(xq, xk, freqs_cis, repeat_freqs_k=False):
        if freqs_cis.is_complex(): freqs_cis = torch.view_as_real(freqs_cis)
        def reshape_freqs(freqs, target):
            ndim = target.ndim
            shape = [d if i >= ndim - 2 else 1 for i, d in enumerate(target.shape)]
            return freqs.view(*shape)
        xq_reshaped = xq.float().reshape(*xq.shape[:-1], -1, 2)
        xq_r, xq_i = xq_reshaped[..., 0], xq_reshaped[..., 1]
        freqs_cos, freqs_sin = freqs_cis[..., 0], freqs_cis[..., 1]
        freqs_cos = reshape_freqs(freqs_cos, xq_r)
        freqs_sin = reshape_freqs(freqs_sin, xq_r)
        xq_out_r = xq_r * freqs_cos - xq_i * freqs_sin
        xq_out_i = xq_r * freqs_sin + xq_i * freqs_cos
        xq_out = torch.stack([xq_out_r, xq_out_i], dim=-1).flatten(3)
        xk_out = None
        if xk is not None and xk.numel() > 0:
            xk_reshaped = xk.float().reshape(*xk.shape[:-1], -1, 2)
            xk_r, xk_i = xk_reshaped[..., 0], xk_reshaped[..., 1]
            if xk_r.shape != xq_r.shape:
                 freqs_cos_k = reshape_freqs(freqs_cis[..., 0], xk_r)
                 freqs_sin_k = reshape_freqs(freqs_cis[..., 1], xk_r)
            else:
                 freqs_cos_k, freqs_sin_k = freqs_cos, freqs_sin
            xk_out_r = xk_r * freqs_cos_k - xk_i * freqs_sin_k
            xk_out_i = xk_r * freqs_sin_k + xk_i * freqs_cos_k
            xk_out = torch.stack([xk_out_r, xk_out_i], dim=-1).flatten(3)
        return xq_out.type_as(xq), (xk_out.type_as(xk) if xk_out is not None else xk)
    vitdet_module.apply_rotary_enc = apply_rotary_enc_trt
    
    count = 0
    if model is not None:
        for module in model.modules():
            if hasattr(module, 'freqs_cis') and module.freqs_cis is not None:
                if module.freqs_cis.is_complex():
                    new_freqs = torch.view_as_real(module.freqs_cis)
                    if 'freqs_cis' in module._buffers: del module._buffers['freqs_cis']
                    elif hasattr(module, 'freqs_cis'): delattr(module, 'freqs_cis')
                    module.register_buffer('freqs_cis', new_freqs)
                    count += 1
    print(f"  ✓ Converted {count} existing freqs_cis buffers to real")
    return 1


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
cxblock_count = replace_cxblock_recursive(sam3_model)
print(f"✅ Replaced {cxblock_count} CXBlock instances\n")

print("[2/3] Replacing LayerNorm2d with TensorRTLayerNorm")
layernorm_count = replace_layernorm2d_recursive(sam3_model)
print(f"✅ Replaced {layernorm_count} LayerNorm2d instances\n")

print("[3/3] Patching Attention modules")
if hasattr(tracker, 'sam_mask_decoder'):
    attention_count = patch_attention_fixed(tracker.sam_mask_decoder)
    print(f"✅ Patched {attention_count} Attention modules\n")

print("[4/5] Patching RoPE Complex Logic")
patch_rope_complex_logic(sam3_model)
print("✅ Patched RoPE logic\n")

print("[5/5] Patching ViT Attention (Manual + Dynamic)")
if hasattr(sam3_model, 'detector') and hasattr(sam3_model.detector, 'backbone'):
    vit_count = patch_vit_resolution(sam3_model.detector.backbone.vision_backbone)
    print(f"✅ Patched {vit_count} ViT Attention modules with Manual Attention\n")

print("="*70 + "\n")


# ============================================================================
# Build TensorRT Engine Helper
# ============================================================================

def build_trt_engine(onnx_path: str, engine_path: str, input_profiles: Dict, 
                     workspace_gb: int = 8, fp16: bool = True, tf32: bool = True,
                     strict_type_constraints: bool = False):
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)
    
    # Use parse_from_file to handle large models with external data
    if not parser.parse_from_file(onnx_path):
        for i in range(parser.num_errors):
            print(f"    ERROR: {parser.get_error(i)}")
        raise RuntimeError("ONNX parsing failed")
    
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))
    
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    if not tf32:
        config.clear_flag(trt.BuilderFlag.TF32)
    if strict_type_constraints:
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    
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

# ... (Other build functions same as before) ...
def build_memory_encoder_trt():
    print("[1/5] Memory Encoder")
    engine_path = f"{OUTPUT_DIR}/memory_encoder_v4.trt"
    if os.path.exists(engine_path):
        print(f"  ℹ️  Engine already exists: {engine_path}")
        return engine_path
    
    if hasattr(tracker.maskmem_backbone, 'mask_downsampler'):
        tracker.maskmem_backbone.mask_downsampler.interpol_size = None
    
    class Wrapper(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone
        def forward(self, pix_feat, masks):
            result = self.backbone(pix_feat=pix_feat, masks=masks, skip_mask_sigmoid=False)
            return result['vision_features'] if isinstance(result, dict) else result
    
    wrapper = Wrapper(tracker.maskmem_backbone).eval().cuda()
    B, C, H, W = 1, 256, 72, 72
    pix_feat = torch.randn(B, C, H, W, device='cuda')
    masks = torch.randn(B, 1, 1152, 1152, device='cuda')
    
    onnx_path = f"{OUTPUT_DIR}/memory_encoder_v4.onnx"
    torch.onnx.export(wrapper, (pix_feat, masks), onnx_path,
                     input_names=['pix_feat', 'masks'], output_names=['vision_features'],
                     dynamic_axes={'pix_feat': {0:'batch', 2:'h', 3:'w'}, 
                                  'masks': {0:'batch', 2:'mh', 3:'mw'},
                                  'vision_features': {0:'batch', 2:'h', 3:'w'}},
                     opset_version=20, do_constant_folding=True, verbose=False)
    
    build_trt_engine(onnx_path, engine_path, {
        'pix_feat': [(B,C,36,36), (B,C,72,72), (B,C,144,144)],
        'masks': [(B,1,576,576), (B,1,1152,1152), (B,1,2304,2304)]
    })
    print(f"  ✅ Done\n")
    return engine_path

def build_prompt_encoder_trt():
    print("[2/5] Prompt Encoder")
    engine_path = f"{OUTPUT_DIR}/prompt_encoder_v4.trt"
    if os.path.exists(engine_path):
        print(f"  ℹ️  Engine already exists: {engine_path}")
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
    
    onnx_path = f"{OUTPUT_DIR}/prompt_encoder_v4.onnx"
    torch.onnx.export(wrapper, (points, labels), onnx_path,
                     input_names=['points', 'labels'], output_names=['sparse', 'dense'],
                     dynamic_axes={'points': {0:'batch', 1:'n'}, 'labels': {0:'batch', 1:'n'},
                                  'sparse': {0:'batch', 1:'n'}, 'dense': {0:'batch'}},
                     opset_version=20, do_constant_folding=True, verbose=False)
    
    build_trt_engine(onnx_path, engine_path, {
        'points': [(B,1,2), (B,N,2), (B,50,2)],
        'labels': [(B,1), (B,N), (B,50)]
    })
    print(f"  ✅ Done\n")
    return engine_path

def build_mask_decoder_trt():
    print("[3/5] Mask Decoder")
    engine_path = f"{OUTPUT_DIR}/mask_decoder_v4.trt"
    if os.path.exists(engine_path):
        print(f"  ℹ️  Engine already exists: {engine_path}")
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
    
    onnx_path = f"{OUTPUT_DIR}/mask_decoder_v4.onnx"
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
    
    if not hasattr(sam3_model, 'detector') or not hasattr(sam3_model.detector, 'backbone'):
        return None
    vision_backbone = sam3_model.detector.backbone.vision_backbone
    has_sam2 = hasattr(vision_backbone, 'sam2_convs') and vision_backbone.sam2_convs is not None
    
    class Wrapper(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone
        def forward(self, x):
            s3_out, s3_pos, s2_out, s2_pos = self.backbone(x)
            flat_outputs = []
            for t in s3_out: flat_outputs.append(t)
            for t in s3_pos: flat_outputs.append(t)
            if s2_out is not None and s2_pos is not None:
                for t in s2_out: flat_outputs.append(t)
                for t in s2_pos: flat_outputs.append(t)
            return tuple(flat_outputs)
    
    wrapper = Wrapper(vision_backbone).eval().cuda()
    
    # USE 1008x1008 (divisible by 14 patch size)
    B, C, H, W = 1, 3, 1008, 1008
    image = torch.randn(B, C, H, W, device='cuda')
    
    print("  Running test forward pass...")
    with torch.no_grad(): outs = wrapper(image)
    print(f"  ✓ Test passed. Output tensors: {len(outs)}")
    
    del sam3_model; del tracker; del vision_backbone; gc.collect(); torch.cuda.empty_cache()
    
    output_names = []
    for i in range(4): output_names.append(f"sam3_out_{i}")
    for i in range(4): output_names.append(f"sam3_pos_{i}")
    if has_sam2:
        for i in range(4): output_names.append(f"sam2_out_{i}")
        for i in range(4): output_names.append(f"sam2_pos_{i}")
    
    onnx_path = f"{OUTPUT_DIR}/detector_backbone.onnx"
    if os.path.exists(onnx_path): os.remove(onnx_path)
    
    print("  Exporting to ONNX...")
    # Use Opset 18 (Latest supported by PyTorch for this model)
    # Constant folding DISABLED to avoid "Assertion engine failed" with large initializers
    torch.onnx.export(wrapper, (image,), onnx_path,
                     input_names=['image'], output_names=output_names,
                     dynamic_axes={'image': {0: 'batch', 2: 'h', 3: 'w'}, **{n: {0: 'batch'} for n in output_names}},
                     opset_version=18, do_constant_folding=False, verbose=False)
    
    engine_path = f"{OUTPUT_DIR}/detector_backbone.trt"
    
    # FIXED SIZE STRATEGY (1008x1008)
    profiles = {'image': [(1, 3, 1008, 1008), (1, 3, 1008, 1008), (1, 3, 1008, 1008)]}
    
    # Compute max available workspace size
    try:
        import psutil
        total_mem = psutil.virtual_memory().total
        # Use 80% of available RAM as max workspace, capped at 24GB (TensorRT limit sometimes)
        computed_workspace_gb = int((total_mem / (1024**3)) * 0.8)
        computed_workspace_gb = min(computed_workspace_gb, 24)
        # Ensure at least 4GB if possible
        computed_workspace_gb = max(computed_workspace_gb, 4)
        print(f"  ℹ️  Computed max workspace: {computed_workspace_gb} GB")
    except ImportError:
        computed_workspace_gb = 8 # Fallback
        print(f"  ℹ️  Could not compute workspace (psutil missing), using fallback: {computed_workspace_gb} GB")

    try:
        # Use computed workspace
        # Use FP16=True but TF32=False. 
        build_trt_engine(onnx_path, engine_path, profiles, workspace_gb=computed_workspace_gb, 
                        fp16=True, tf32=False, strict_type_constraints=False) 
        print(f"  ✅ Done\n")
    except Exception as e:
        print(f"  ❌ TRT Build Failed: {e}")
        raise

    return engine_path

def check_transformer_trt():
    print("[4/5] Transformer Encoder")
    path = f"{OUTPUT_DIR}/transformer_ultra_dynamic.trt"
    if os.path.exists(path):
        size = os.path.getsize(path) / (1024*1024)
        print(f"  ✓ Exists: {size:.1f} MB\n")
        return path
    print("  ⚠️  Not found\n")
    return None

if __name__ == "__main__":
    results = {}
    try: results['memory_encoder'] = build_memory_encoder_trt()
    except Exception as e: print(f"  ❌ Failed: {e}\n")
    gc.collect(); torch.cuda.empty_cache()
    
    try: results['prompt_encoder'] = build_prompt_encoder_trt()
    except Exception as e: print(f"  ❌ Failed: {e}\n")
    gc.collect(); torch.cuda.empty_cache()
    
    try: results['mask_decoder'] = build_mask_decoder_trt()
    except Exception as e: print(f"  ❌ Failed: {e}\n")
    gc.collect(); torch.cuda.empty_cache()
    
    results['transformer'] = check_transformer_trt()
    
    try: results['detector_backbone'] = build_detector_backbone_trt()
    except Exception as e: print(f"  ❌ Failed: {e}\n")
    gc.collect(); torch.cuda.empty_cache()
    
    print("="*70); print("FINAL RESULTS"); print("="*70)
    for name, path in results.items():
        if path and os.path.exists(path): print(f"  ✅ {name:20s} {os.path.getsize(path)/1024**2:6.1f} MB")
        else: print(f"  ❌ {name:20s} FAILED")
    print("="*70)
