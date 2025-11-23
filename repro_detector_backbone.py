
import torch
import torch.nn as nn
import torch.nn.functional as F
import tensorrt as trt
import sys
import os
from typing import Dict
import gc
import math
import shutil

# Setup paths
sys.path.insert(0, "/workspace/sam3")
sys.path.insert(0, "/workspace/sam3/sam3")

import sam3.model_builder as model_builder
from sam3.model.model_misc import LayerNorm2d
from sam3.model.memory import CXBlock

OUTPUT_DIR = "/workspace/sam3/tensorrt_optimized"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================================
# Helpers
# ============================================================================

class TensorRTLayerNorm(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Manual LayerNorm to avoid potential Myelin/Opset issues
        x = x.permute(0, 2, 3, 1) # (N, H, W, C)
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight * x + self.bias
        x = x.permute(0, 3, 1, 2) # (N, C, H, W)
        return x

class TensorRTCompatibleCXBlock(nn.Module):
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

def replace_layernorm2d_recursive(module):
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, LayerNorm2d):
            num_channels = child.weight.shape[0]
            eps = child.eps if hasattr(child, 'eps') else 1e-6
            new_norm = TensorRTLayerNorm(num_channels, eps)
            with torch.no_grad():
                new_norm.weight.copy_(child.weight)
                new_norm.bias.copy_(child.bias)
            setattr(module, name, new_norm)
            count += 1
        else:
            count += replace_layernorm2d_recursive(child)
    return count

def replace_cxblock_recursive(module):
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
                    new_block.norm.weight.copy_(child.norm.weight)
                    new_block.norm.bias.copy_(child.norm.bias)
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
            count += replace_cxblock_recursive(child)
    return count

def patch_vit_resolution(module):
    from sam3.model.vitdet import Attention, compute_axial_cis
    import math
    
    count = 0
    for name, child in module.named_modules():
        if isinstance(child, Attention):
            # 1. Patch RoPE to handle dynamic shapes
            if child.use_rope:
                def _apply_rope_dynamic(self, q, k):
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
                        # Use pow(0.5) logic compatible with ONNX
                        curr_h = torch.pow(L_spatial.float(), 0.5).to(torch.int64)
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
            
            # 2. FORCE Manual Attention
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

                scale = float(self.scale) 
                q = q * scale
                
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
    try:
        import sam3.model.vitdet as vitdet_module
    except ImportError:
        return 0
    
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
    return 1

def build_trt_engine(onnx_path: str, engine_path: str, input_profiles: Dict, 
                     workspace_gb: int = 8, fp16: bool = True, tf32: bool = True,
                     strict_type_constraints: bool = False, bf16: bool = False):
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)
    
    if not parser.parse_from_file(onnx_path):
        for i in range(parser.num_errors):
            print(f"    ERROR: {parser.get_error(i)}")
        raise RuntimeError("ONNX parsing failed")
    
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))
    # config.builder_optimization_level = 0 # Removing this as it didn't help
    
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    if not tf32:
        config.clear_flag(trt.BuilderFlag.TF32)
    if bf16:
        config.set_flag(trt.BuilderFlag.BF16)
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
# Main
# ============================================================================

def main():
    print("Initializing SAM3 Model...")
    device = torch.device("cuda")
    sam3_model = model_builder.build_sam3_video_model(device=device, strict_state_dict_loading=False)
    
    print("Applying patches...")
    patch_rope_complex_logic(sam3_model)
    replace_cxblock_recursive(sam3_model)
    replace_layernorm2d_recursive(sam3_model)
    patch_vit_resolution(sam3_model.detector.backbone.vision_backbone)
    
    # Prepare wrapper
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

    vision_backbone = sam3_model.detector.backbone.vision_backbone
    print(f"First param dtype: {next(vision_backbone.parameters()).dtype}")
    
    # USE FP32 Model for safety first
    wrapper = Wrapper(vision_backbone).eval().cuda()
    
    # Delete the rest of the model
    sam3_model.detector.backbone.vision_backbone = nn.Identity() # Break link
    del sam3_model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Memory after cleanup: {torch.cuda.memory_allocated()/1024**3:.2f} GB")

    # Test Forward
    print("Testing forward pass...")
    B, C, H, W = 1, 3, 1024, 1024
    image = torch.randn(B, C, H, W, device='cuda')
    
    with torch.no_grad():
        wrapper(image)
    print("Forward pass success.")
    
    # Export ONNX
    output_names = []
    for i in range(4): output_names.append(f"sam3_out_{i}")
    for i in range(4): output_names.append(f"sam3_pos_{i}")
    has_sam2 = hasattr(vision_backbone, 'sam2_convs') and vision_backbone.sam2_convs is not None
    if has_sam2:
        for i in range(4): output_names.append(f"sam2_out_{i}")
        for i in range(4): output_names.append(f"sam2_pos_{i}")
        
    onnx_path = f"{OUTPUT_DIR}/detector_backbone_dynamic.onnx"
    print(f"Exporting to {onnx_path}...")
    
    # Export with smaller size to avoid OOM, but with dynamic axes
    B_exp, C_exp, H_exp, W_exp = 1, 3, 512, 512
    image_exp = torch.randn(B_exp, C_exp, H_exp, W_exp, device='cuda')

    # USE OPSET 17 for modern features
    torch.onnx.export(wrapper, (image_exp,), onnx_path,
                     input_names=['image'], output_names=output_names,
                     dynamic_axes={'image': {0: 'batch', 2: 'h', 3: 'w'}, **{n: {0: 'batch'} for n in output_names}},
                     opset_version=17, do_constant_folding=False, verbose=False)
                     
    # Build Engine
    engine_path = f"{OUTPUT_DIR}/detector_backbone_dynamic.trt"
    
    profiles = {
        'image': [
            (1, 3, 512, 512),   # Min
            (1, 3, 512, 512),   # Opt
            (1, 3, 512, 512)    # Max
        ]
    }
    
    # Get memory
    free_mem, total_mem = torch.cuda.mem_get_info()
    workspace_gb = int((free_mem / (1024**3)) * 0.9) # Use 90% of FREE memory
    print(f"Using workspace: {workspace_gb} GB")
    
    print("Building TRT Engine...")
    try:
        # Disable TF32 for Turing (SM75)
        # Try FP32 first (fp16=False)
        build_trt_engine(onnx_path, engine_path, profiles, workspace_gb=workspace_gb, 
                        fp16=False, tf32=False, strict_type_constraints=True)
        print("SUCCESS!")
    except Exception as e:
        print(f"FAILURE: {e}")

if __name__ == "__main__":
    main()
