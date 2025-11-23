"""
Build TensorRT engines for ALL SAM3 components:
1. Transformer Encoder (already done)
2. Memory Encoder (maskmem_backbone)
3. Mask Decoder (sam_mask_decoder)
4. Prompt Encoder (sam_prompt_encoder)
5. Detector Backbone (if available)

This script creates optimized TensorRT engines with FP16 for maximum performance.
"""

import torch
import torch.nn as nn
import numpy as np
import tensorrt as trt
import sys
import os
from typing import Dict, Any

sys.path.insert(0, "/workspace/sam3")
sys.path.insert(0, "/workspace/sam3/sam3")

import sam3.model_builder as model_builder

# Output directory for TensorRT engines
OUTPUT_DIR = "/workspace/sam3/tensorrt_optimized"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("="*70)
print("SAM3 Full TensorRT Optimization - Build All Engines")
print("="*70 + "\n")

# Load SAM3
print("Loading SAM3...")
device = torch.device("cuda")
sam3_model = model_builder.build_sam3_video_model(device=device, strict_state_dict_loading=False)
tracker = sam3_model.tracker
print("✓ SAM3 loaded\n")


# ============================================================================
# 1. MEMORY ENCODER (maskmem_backbone)
# ============================================================================

class MemoryEncoderWrapper(nn.Module):
    """Wrapper for Memory Encoder with standardized inputs/outputs"""
    def __init__(self, maskmem_backbone):
        super().__init__()
        self.maskmem_backbone = maskmem_backbone
    
    def forward(self, vision_features, vision_pos_embeds, feat_sizes, masks):
        """
        Args:
            vision_features: [B, C, H, W] tensor
            vision_pos_embeds: List[Tensor] - position embeddings
            feat_sizes: List of (h, w) tuples
            masks: [B, 1, H_mask, W_mask] tensor
        Returns:
            pix_feat: [B, C, H, W] tensor
        """
        return self.maskmem_backbone(
            pix_feat=vision_features,
            masks=masks,
            skip_mask_sigmoid=False
        )


def build_memory_encoder_trt():
    print("[1/5] Building Memory Encoder TensorRT Engine")
    print("-" * 70)
    
    # Define input shapes
    # Memory encoder processes downsampled features and masks
    B = 1
    C = 256  # hidden_dim
    H, W = 72, 72  # typical feature map size (1008/14 = 72)
    H_mask, W_mask = 288, 288  # mask size (typically 4x feature size)
    
    # Create example inputs
    vision_features = torch.randn(B, C, H, W, dtype=torch.float32, device='cuda')
    masks = torch.randn(B, 1, H_mask, W_mask, dtype=torch.float32, device='cuda')
    
    # Simplified wrapper that only takes the essential inputs
    class SimpleMemoryEncoderWrapper(nn.Module):
        def __init__(self, maskmem_backbone):
            super().__init__()
            self.maskmem_backbone = maskmem_backbone
            # Patch the mask downsampler to disable antialias for ONNX export
            if hasattr(self.maskmem_backbone, 'mask_downsampler'):
                self._original_forward = self.maskmem_backbone.mask_downsampler.forward
                self.maskmem_backbone.mask_downsampler.forward = self._patched_downsampler_forward
        
        def _patched_downsampler_forward(self, x):
            """Patched forward that disables antialias in interpolate"""
            import torch.nn.functional as F
            downsampler = self.maskmem_backbone.mask_downsampler
            
            if downsampler.interpol_size is not None and downsampler.interpol_size != list(x.shape[-2:]):
                x = F.interpolate(
                    x.float(),
                    size=downsampler.interpol_size,
                    align_corners=False,
                    mode="bilinear",
                    antialias=False,  # Changed from True for ONNX compatibility
                )
            return downsampler.encoder(x)
        
        def forward(self, pix_feat, masks):
            result = self.maskmem_backbone(
                pix_feat=pix_feat,
                masks=masks,
                skip_mask_sigmoid=False
            )
            # Extract only the vision_features tensor from dict
            if isinstance(result, dict):
                return result['vision_features']
            return result
    
    simple_wrapper = SimpleMemoryEncoderWrapper(tracker.maskmem_backbone).eval().cuda()
    
    # Test forward pass
    print("  Testing forward pass...")
    with torch.no_grad():
        output = simple_wrapper(vision_features, masks)
    # Check if output is dict or tensor
    if isinstance(output, dict):
        print(f"  ✓ Output (dict):")
        for k, v in output.items():
            if isinstance(v, torch.Tensor):
                print(f"    - {k}: {v.shape}")
    else:
        print(f"  ✓ Output shape: {output.shape}")
    
    # Export to ONNX
    onnx_path = f"{OUTPUT_DIR}/memory_encoder.onnx"
    print(f"  Exporting to ONNX: {onnx_path}")
    
    torch.onnx.export(
        simple_wrapper,
        (vision_features, masks),
        onnx_path,
        input_names=['pix_feat', 'masks'],
        output_names=['output'],
        dynamic_axes={
            'pix_feat': {0: 'batch', 2: 'height', 3: 'width'},
            'masks': {0: 'batch', 2: 'mask_height', 3: 'mask_width'},
            'output': {0: 'batch', 2: 'height', 3: 'width'}
        },
        opset_version=20,  # Use latest opset for better LayerNorm support
        do_constant_folding=True,
        verbose=False,
        export_params=True
    )
    print("  ✓ ONNX exported")
    
    # Build TensorRT engine
    engine_path = f"{OUTPUT_DIR}/memory_encoder.trt"
    print(f"  Building TensorRT engine: {engine_path}")
    
    build_trt_engine(
        onnx_path=onnx_path,
        engine_path=engine_path,
        input_profiles={
            'pix_feat': [(B, C, 36, 36), (B, C, 72, 72), (B, C, 144, 144)],
            'masks': [(B, 1, 144, 144), (B, 1, 288, 288), (B, 1, 576, 576)],
        }
    )
    print("  ✅ Memory Encoder TensorRT engine built\n")
    
    return engine_path


# ============================================================================
# 2. PROMPT ENCODER (sam_prompt_encoder)
# ============================================================================

def build_prompt_encoder_trt():
    print("[2/5] Building Prompt Encoder TensorRT Engine")
    print("-" * 70)
    
    # Prompt encoder is complex with optional inputs - simplify for common case
    class PromptEncoderWrapper(nn.Module):
        def __init__(self, prompt_encoder):
            super().__init__()
            self.prompt_encoder = prompt_encoder
        
        def forward(self, points, point_labels):
            """
            Simplified prompt encoder for point prompts only
            Args:
                points: [B, N, 2] - point coordinates
                point_labels: [B, N] - point labels (0=neg, 1=pos)
            Returns:
                sparse_embeddings: [B, N, C]
                dense_embeddings: [B, C, H, W]
            """
            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=(points, point_labels),
                boxes=None,
                masks=None,
            )
            return sparse_embeddings, dense_embeddings
    
    wrapper = PromptEncoderWrapper(tracker.sam_prompt_encoder).eval().cuda()
    
    # Define input shapes
    B = 1
    N = 10  # number of points
    
    # Create example inputs
    points = torch.randn(B, N, 2, dtype=torch.float32, device='cuda') * 512  # scaled to image size
    point_labels = torch.randint(0, 2, (B, N), dtype=torch.float32, device='cuda')
    
    # Test forward pass
    print("  Testing forward pass...")
    with torch.no_grad():
        sparse_emb, dense_emb = wrapper(points, point_labels)
    print(f"  ✓ Sparse embedding shape: {sparse_emb.shape}")
    print(f"  ✓ Dense embedding shape: {dense_emb.shape}")
    
    # Export to ONNX
    onnx_path = f"{OUTPUT_DIR}/prompt_encoder.onnx"
    print(f"  Exporting to ONNX: {onnx_path}")
    
    torch.onnx.export(
        wrapper,
        (points, point_labels),
        onnx_path,
        input_names=['points', 'point_labels'],
        output_names=['sparse_embeddings', 'dense_embeddings'],
        dynamic_axes={
            'points': {0: 'batch', 1: 'num_points'},
            'point_labels': {0: 'batch', 1: 'num_points'},
            'sparse_embeddings': {0: 'batch', 1: 'num_points'},
            'dense_embeddings': {0: 'batch'}
        },
        opset_version=20,  # Use latest opset for better support
        do_constant_folding=True,
        verbose=False,
        export_params=True
    )
    print("  ✓ ONNX exported")
    
    # Build TensorRT engine
    engine_path = f"{OUTPUT_DIR}/prompt_encoder.trt"
    print(f"  Building TensorRT engine: {engine_path}")
    
    build_trt_engine(
        onnx_path=onnx_path,
        engine_path=engine_path,
        input_profiles={
            'points': [(B, 1, 2), (B, N, 2), (B, 50, 2)],
            'point_labels': [(B, 1), (B, N), (B, 50)],
        }
    )
    print("  ✅ Prompt Encoder TensorRT engine built\n")
    
    return engine_path


# ============================================================================
# 3. MASK DECODER (sam_mask_decoder)
# ============================================================================

def build_mask_decoder_trt():
    print("[3/5] Building Mask Decoder TensorRT Engine")
    print("-" * 70)
    
    # Check if mask decoder uses high_res_features
    use_high_res = tracker.sam_mask_decoder.use_high_res_features
    print(f"  ℹ️  Mask decoder use_high_res_features: {use_high_res}")
    
    if use_high_res:
        print("  ⚠️  This mask decoder requires high_res_features which")
        print("     adds complexity to TensorRT export. Skipping for now.")
        print("     For best results, use a model with use_high_res_features=False\n")
        return None
    
    class MaskDecoderWrapper(nn.Module):
        def __init__(self, mask_decoder):
            super().__init__()
            self.mask_decoder = mask_decoder
        
        def forward(self, image_embeddings, image_pe, sparse_prompt_embeddings, dense_prompt_embeddings):
            """
            Args:
                image_embeddings: [B, C, H, W]
                image_pe: [B, C, H, W]
                sparse_prompt_embeddings: [B, N, C]
                dense_prompt_embeddings: [B, C, H, W]
            Returns:
                masks: [B, num_masks, H*4, W*4]
                iou_predictions: [B, num_masks]
            """
            masks, iou_pred, _, _ = self.mask_decoder(
                image_embeddings=image_embeddings,
                image_pe=image_pe,
                sparse_prompt_embeddings=sparse_prompt_embeddings,
                dense_prompt_embeddings=dense_prompt_embeddings,
                multimask_output=True,
                repeat_image=False,
                high_res_features=None,
            )
            return masks, iou_pred
    
    wrapper = MaskDecoderWrapper(tracker.sam_mask_decoder).eval().cuda()
    
    # Define input shapes
    B = 1
    C = 256
    H, W = 72, 72
    N = 10  # num prompts
    
    # Create example inputs
    image_embeddings = torch.randn(B, C, H, W, dtype=torch.float32, device='cuda')
    image_pe = torch.randn(B, C, H, W, dtype=torch.float32, device='cuda')
    sparse_prompt_embeddings = torch.randn(B, N, C, dtype=torch.float32, device='cuda')
    dense_prompt_embeddings = torch.randn(B, C, H, W, dtype=torch.float32, device='cuda')
    
    # Test forward pass
    print("  Testing forward pass...")
    with torch.no_grad():
        masks, iou_pred = wrapper(image_embeddings, image_pe, sparse_prompt_embeddings, dense_prompt_embeddings)
    print(f"  ✓ Masks shape: {masks.shape}")
    print(f"  ✓ IoU predictions shape: {iou_pred.shape}")
    
    # Export to ONNX
    onnx_path = f"{OUTPUT_DIR}/mask_decoder.onnx"
    print(f"  Exporting to ONNX: {onnx_path}")
    
    torch.onnx.export(
        wrapper,
        (image_embeddings, image_pe, sparse_prompt_embeddings, dense_prompt_embeddings),
        onnx_path,
        input_names=['image_embeddings', 'image_pe', 'sparse_prompt_embeddings', 'dense_prompt_embeddings'],
        output_names=['masks', 'iou_predictions'],
        dynamic_axes={
            'image_embeddings': {0: 'batch', 2: 'height', 3: 'width'},
            'image_pe': {0: 'batch', 2: 'height', 3: 'width'},
            'sparse_prompt_embeddings': {0: 'batch', 1: 'num_prompts'},
            'dense_prompt_embeddings': {0: 'batch', 2: 'height', 3: 'width'},
            'masks': {0: 'batch'},
            'iou_predictions': {0: 'batch'}
        },
        opset_version=20,  # Use latest opset for better support
        do_constant_folding=True,
        verbose=False,
        export_params=True
    )
    print("  ✓ ONNX exported")
    
    # Build TensorRT engine
    engine_path = f"{OUTPUT_DIR}/mask_decoder.trt"
    print(f"  Building TensorRT engine: {engine_path}")
    
    build_trt_engine(
        onnx_path=onnx_path,
        engine_path=engine_path,
        input_profiles={
            'image_embeddings': [(B, C, 36, 36), (B, C, 72, 72), (B, C, 144, 144)],
            'image_pe': [(B, C, 36, 36), (B, C, 72, 72), (B, C, 144, 144)],
            'sparse_prompt_embeddings': [(B, 1, C), (B, N, C), (B, 50, C)],
            'dense_prompt_embeddings': [(B, C, 36, 36), (B, C, 72, 72), (B, C, 144, 144)],
        }
    )
    print("  ✅ Mask Decoder TensorRT engine built\n")
    
    return engine_path


# ============================================================================
# 4. DETECTOR BACKBONE (if available)
# ============================================================================

def build_detector_backbone_trt():
    print("[4/5] Building Detector Backbone TensorRT Engine")
    print("-" * 70)
    
    if not hasattr(sam3_model, 'detector') or not hasattr(sam3_model.detector, 'backbone'):
        print("  ⚠️  No detector backbone found, skipping\n")
        return None
    
    # Clear GPU memory before attempting this large export
    import gc
    torch.cuda.empty_cache()
    gc.collect()
    
    backbone = sam3_model.detector.backbone
    
    # Check if backbone requires additional inputs like captions
    import inspect
    sig = inspect.signature(backbone.forward)
    requires_captions = 'captions' in sig.parameters
    
    if requires_captions:
        print("  ℹ️  Detector backbone requires captions (VL backbone)")
        print("  ⚠️  VL backbones are very large and may cause OOM during ONNX export")
        print("     Skipping detector backbone for now to avoid OOM\n")
        return None
    
    # Define input shapes
    B = 1
    C = 3  # RGB
    H, W = 1008, 1008  # input image size
    
    # Create example input
    image = torch.randn(B, C, H, W, dtype=torch.float32, device='cuda')
    
    # Test forward pass
    print("  Testing forward pass...")
    with torch.no_grad():
        features = wrapper(image)
    
    if isinstance(features, dict):
        print(f"  ✓ Output features (dict):")
        for k, v in features.items():
            if isinstance(v, torch.Tensor):
                print(f"    - {k}: {v.shape}")
    elif isinstance(features, (list, tuple)):
        print(f"  ✓ Output features (list/tuple):")
        for i, f in enumerate(features):
            print(f"    - [{i}]: {f.shape}")
    else:
        print(f"  ✓ Output features: {features.shape}")
    
    # Export to ONNX
    onnx_path = f"{OUTPUT_DIR}/detector_backbone.onnx"
    print(f"  Exporting to ONNX: {onnx_path}")
    
    # Wrapper to handle dict/list outputs and ensure single tensor output for TRT
    class ONNXBackboneWrapper(nn.Module):
        def __init__(self, wrapped_backbone):
            super().__init__()
            self.wrapped_backbone = wrapped_backbone
        
        def forward(self, x):
            out = self.wrapped_backbone(x)
            if isinstance(out, dict):
                # Return first tensor from dict
                return list(out.values())[0]
            elif isinstance(out, (list, tuple)):
                # Return first tensor from list/tuple
                return out[0]
            else:
                return out
    
    onnx_wrapper = ONNXBackboneWrapper(wrapper).eval().cuda()
    
    torch.onnx.export(
        onnx_wrapper,
        image,
        onnx_path,
        input_names=['image'],
        output_names=['output'],
        dynamic_axes={
            'image': {0: 'batch', 2: 'height', 3: 'width'},
            'output': {0: 'batch'}
        },
        opset_version=18,
        do_constant_folding=True,
        verbose=False
    )
    print("  ✓ ONNX exported")
    
    # Build TensorRT engine
    engine_path = f"{OUTPUT_DIR}/detector_backbone.trt"
    print(f"  Building TensorRT engine: {engine_path}")
    
    build_trt_engine(
        onnx_path=onnx_path,
        engine_path=engine_path,
        input_profiles={
            'image': [(B, C, 504, 504), (B, C, 1008, 1008), (B, C, 2016, 2016)],
        }
    )
    print("  ✅ Detector Backbone TensorRT engine built\n")
    
    return engine_path


# ============================================================================
# 5. TRANSFORMER ENCODER (use existing)
# ============================================================================

def check_transformer_encoder_trt():
    print("[5/5] Checking Transformer Encoder TensorRT Engine")
    print("-" * 70)
    
    engine_path = f"{OUTPUT_DIR}/transformer_ultra_dynamic.trt"
    
    if os.path.exists(engine_path):
        print(f"  ✓ Transformer encoder engine already exists: {engine_path}")
        print("  (Built by build_ultra_dynamic_tensorrt.py)\n")
        return engine_path
    else:
        print(f"  ⚠️  Transformer encoder engine not found!")
        print(f"  Please run: python3 build_ultra_dynamic_tensorrt.py")
        print()
        return None


# ============================================================================
# HELPER: Build TensorRT Engine
# ============================================================================

def build_trt_engine(onnx_path: str, engine_path: str, input_profiles: Dict[str, list], 
                     workspace_gb: int = 8, fp16: bool = True):
    """
    Build TensorRT engine from ONNX model.
    
    Args:
        onnx_path: Path to ONNX model
        engine_path: Path to save TensorRT engine
        input_profiles: Dict of input_name -> [(min_shape), (opt_shape), (max_shape)]
        workspace_gb: Workspace size in GB
        fp16: Enable FP16 precision
    """
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)
    
    # Parse ONNX
    print(f"    Parsing ONNX...")
    if not parser.parse_from_file(onnx_path):
        for error in range(parser.num_errors):
            print(f"    ERROR: {parser.get_error(error)}")
        raise RuntimeError("Failed to parse ONNX")
    
    # Configure builder
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))
    
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print(f"    FP16 mode enabled")
    
    # Set optimization profiles
    profile = builder.create_optimization_profile()
    
    for input_name, shapes in input_profiles.items():
        min_shape, opt_shape, max_shape = shapes
        profile.set_shape(input_name, min_shape, opt_shape, max_shape)
        print(f"    Profile for '{input_name}':")
        print(f"      min: {min_shape}")
        print(f"      opt: {opt_shape}")
        print(f"      max: {max_shape}")
    
    config.add_optimization_profile(profile)
    
    # Build engine
    print(f"    Building engine (this may take several minutes)...")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        raise RuntimeError("Failed to build TensorRT engine")
    
    # Save engine
    with open(engine_path, 'wb') as f:
        f.write(serialized_engine)
    
    print(f"    ✓ Engine saved to {engine_path}")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("Building TensorRT engines for all SAM3 components...")
    print("This will take 15-30 minutes depending on your hardware.\n")
    
    results = {}
    
    try:
        # 1. Memory Encoder
        results['memory_encoder'] = build_memory_encoder_trt()
    except Exception as e:
        print(f"  ❌ Memory Encoder failed: {e}\n")
        results['memory_encoder'] = None
    
    try:
        # 2. Prompt Encoder  
        results['prompt_encoder'] = build_prompt_encoder_trt()
    except Exception as e:
        print(f"  ❌ Prompt Encoder failed: {e}\n")
        results['prompt_encoder'] = None
    
    try:
        # 3. Mask Decoder
        results['mask_decoder'] = build_mask_decoder_trt()
    except Exception as e:
        print(f"  ❌ Mask Decoder failed: {e}\n")
        results['mask_decoder'] = None
    
    try:
        # 4. Detector Backbone
        results['detector_backbone'] = build_detector_backbone_trt()
    except Exception as e:
        print(f"  ❌ Detector Backbone failed: {e}\n")
        results['detector_backbone'] = None
    
    # 5. Transformer Encoder (check existing)
    results['transformer_encoder'] = check_transformer_encoder_trt()
    
    # Summary
    print("\n" + "="*70)
    print("BUILD SUMMARY")
    print("="*70)
    print("\nTensorRT Engines:")
    for name, path in results.items():
        status = "✅" if path and os.path.exists(path) else "❌"
        print(f"  {status} {name:25s} {path if path else 'FAILED'}")
    
    # Count successes
    success_count = sum(1 for p in results.values() if p and os.path.exists(p))
    total_count = len(results)
    
    print(f"\nSuccess rate: {success_count}/{total_count} ({100*success_count//total_count}%)")
    
    if success_count == total_count:
        print("\n🎉 ALL ENGINES BUILT SUCCESSFULLY!")
    elif success_count >= 3:
        print("\n⚠️  Most engines built successfully. You can proceed with partial optimization.")
    else:
        print("\n❌ Too many failures. Please check the errors above.")
    
    print("="*70)


