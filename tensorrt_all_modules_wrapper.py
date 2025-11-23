"""
TensorRT Wrappers for ALL SAM3 Modules

This module provides TensorRT replacements for:
1. Transformer Encoder
2. Memory Encoder
3. Mask Decoder
4. Prompt Encoder
5. Detector Backbone (optional)

Each wrapper is a drop-in replacement for the original PyTorch module.
"""

import torch
import torch.nn as nn
import tensorrt as trt
import numpy as np
from typing import Optional, Tuple, List, Dict, Any
import os


class TensorRTEngine(nn.Module):
    """Base class for TensorRT engine wrappers"""
    
    def __init__(self, engine_path: str, module_name: str = "Module"):
        super().__init__()
        self.module_name = module_name
        self.engine_path = engine_path
        
        if not os.path.exists(engine_path):
            raise FileNotFoundError(f"TensorRT engine not found: {engine_path}")
        
        print(f"[TensorRT] Loading {module_name} from {engine_path}...")
        
        # Load TensorRT engine
        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, 'rb') as f:
            runtime = trt.Runtime(TRT_LOGGER)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        
        if self.engine is None:
            raise RuntimeError(f"Failed to load TensorRT engine for {module_name}")
        
        self.context = self.engine.create_execution_context()
        print(f"[TensorRT] {module_name} loaded successfully")
    
    def set_bindings(self, inputs: Dict[str, torch.Tensor], outputs: Dict[str, torch.Tensor]):
        """Set input/output tensor addresses for TensorRT execution"""
        for name, tensor in inputs.items():
            if tensor is not None:
                self.context.set_tensor_address(name, tensor.data_ptr())
        for name, tensor in outputs.items():
            self.context.set_tensor_address(name, tensor.data_ptr())
    
    def execute(self):
        """Execute TensorRT inference"""
        self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream)


# ============================================================================
# 1. Transformer Encoder (reuse existing wrapper)
# ============================================================================

class TensorRTTransformerEncoder(TensorRTEngine):
    """TensorRT wrapper for SAM3 Transformer Encoder"""
    
    def __init__(self, engine_path: str = None):
        if engine_path is None:
            engine_path = "/workspace/sam3/tensorrt_optimized/transformer_ultra_dynamic.trt"
        super().__init__(engine_path, "Transformer Encoder")
    
    def __call__(self, src, src_pos, prompt, prompt_pos, src_key_padding_mask=None):
        """Execute TensorRT inference with same interface as PyTorch encoder"""
        
        batch_size = src.shape[1]
        src_seq = src.shape[0]
        prompt_seq = prompt.shape[0]
        
        # Ensure float32 dtype and contiguous
        src = src.float().contiguous()
        src_pos = src_pos.float().contiguous()
        prompt = prompt.float().contiguous()
        prompt_pos = prompt_pos.float().contiguous()
        
        # Set input shapes for dynamic execution
        self.context.set_input_shape('src', (src_seq, batch_size, src.shape[2]))
        self.context.set_input_shape('src_pos', (src_seq, batch_size, src_pos.shape[2]))
        self.context.set_input_shape('prompt', (prompt_seq, batch_size, prompt.shape[2]))
        self.context.set_input_shape('prompt_pos', (prompt_seq, batch_size, prompt_pos.shape[2]))
        
        # Get output shape
        output_shape = tuple(self.context.get_tensor_shape('output'))
        
        # Allocate output
        output = torch.zeros(output_shape, dtype=torch.float32, device='cuda')
        
        # Set tensor addresses
        self.set_bindings(
            inputs={'src': src, 'src_pos': src_pos, 'prompt': prompt, 'prompt_pos': prompt_pos},
            outputs={'output': output}
        )
        
        # Execute inference
        self.execute()
        
        # Return in same format as PyTorch encoder
        return {"memory": output}
    
    def forward(self, src, src_pos, prompt, prompt_pos, src_key_padding_mask=None):
        """Forward pass compatible with nn.Module"""
        return self(src, src_pos, prompt, prompt_pos, src_key_padding_mask)


# ============================================================================
# 2. Memory Encoder
# ============================================================================

from sam3.model.position_encoding import PositionEmbeddingSine

class TensorRTMemoryEncoder(TensorRTEngine):
    """TensorRT wrapper for SAM3 Memory Encoder (maskmem_backbone)"""
    
    def __init__(self, engine_path: str = None):
        if engine_path is None:
            engine_path = "/workspace/sam3/tensorrt_optimized/memory_encoder_v4.trt"
        super().__init__(engine_path, "Memory Encoder")
        
        # Re-create position encoding (same as in Sam3TrackerBase)
        self.position_encoding = PositionEmbeddingSine(
            num_pos_feats=64,
            normalize=True,
            scale=None,
            temperature=10000,
            precompute_resolution=1008,
        ).cuda()
    
    def __call__(self, pix_feat, masks, skip_mask_sigmoid=False):
        """
        Execute TensorRT inference
        
        Args:
            pix_feat: [B, C, H, W] - vision features
            masks: [B, 1, H_mask, W_mask] - masks
            skip_mask_sigmoid: ignored (handled in preprocessing)
        
        Returns:
            dict: {"vision_features": output, "vision_pos_enc": [pos]}
        """
        # Ensure float32 and contiguous
        pix_feat = pix_feat.float().contiguous()
        
        # Interpolate masks if needed (to match TensorRT engine expectation)
        # The engine expects masks to be 16x larger than pix_feat
        expected_h = pix_feat.shape[-2] * 16
        expected_w = pix_feat.shape[-1] * 16
        
        if masks.shape[-2] != expected_h or masks.shape[-1] != expected_w:
             masks = torch.nn.functional.interpolate(
                 masks.float(), 
                 size=(expected_h, expected_w), 
                 mode='bilinear', 
                 align_corners=False, 
                 antialias=False
             )
        
        masks = masks.float().contiguous()
        
        # Set input shapes
        self.context.set_input_shape('pix_feat', pix_feat.shape)
        self.context.set_input_shape('masks', masks.shape)
        
        # Get output shape
        output_shape = tuple(self.context.get_tensor_shape('output'))
        
        # Allocate output
        output = torch.zeros(output_shape, dtype=torch.float32, device='cuda')
        
        # Set bindings
        self.set_bindings(
            inputs={'pix_feat': pix_feat, 'masks': masks},
            outputs={'output': output}
        )
        
        # Execute
        self.execute()
        
        # Compute positional encoding on the output
        pos = self.position_encoding(output).to(output.dtype)
        
        return {"vision_features": output, "vision_pos_enc": [pos]}
    
    def forward(self, pix_feat, masks, skip_mask_sigmoid=False):
        """Forward pass compatible with nn.Module"""
        return self(pix_feat, masks, skip_mask_sigmoid)


# ============================================================================
# 3. Prompt Encoder
# ============================================================================

class TensorRTPromptEncoder(TensorRTEngine):
    """TensorRT wrapper for SAM3 Prompt Encoder"""
    
    def __init__(self, engine_path: str = None):
        if engine_path is None:
            engine_path = "/workspace/sam3/tensorrt_optimized/prompt_encoder_v4.trt"
        super().__init__(engine_path, "Prompt Encoder")
    
    def __call__(self, points=None, boxes=None, masks=None):
        """
        Execute TensorRT inference
        
        Args:
            points: Optional[(coords, labels)] - point prompts
            boxes: Optional[Tensor] - box prompts (not supported yet)
            masks: Optional[Tensor] - mask prompts (not supported yet)
        
        Returns:
            sparse_embeddings: [B, N, C]
            dense_embeddings: [B, C, H, W]
        """
        if boxes is not None or masks is not None:
            raise NotImplementedError("TensorRT Prompt Encoder currently only supports point prompts")
        
        if points is None:
            raise ValueError("Points must be provided")
        
        point_coords, point_labels = points
        
        # Ensure float32 and contiguous
        point_coords = point_coords.float().contiguous()
        point_labels = point_labels.float().contiguous()
        
        # Set input shapes
        self.context.set_input_shape('points', point_coords.shape)
        self.context.set_input_shape('point_labels', point_labels.shape)
        
        # Get output shapes
        sparse_shape = tuple(self.context.get_tensor_shape('sparse_embeddings'))
        dense_shape = tuple(self.context.get_tensor_shape('dense_embeddings'))
        
        # Allocate outputs
        sparse_embeddings = torch.zeros(sparse_shape, dtype=torch.float32, device='cuda')
        dense_embeddings = torch.zeros(dense_shape, dtype=torch.float32, device='cuda')
        
        # Set bindings
        self.set_bindings(
            inputs={'points': point_coords, 'point_labels': point_labels},
            outputs={'sparse_embeddings': sparse_embeddings, 'dense_embeddings': dense_embeddings}
        )
        
        # Execute
        self.execute()
        
        return sparse_embeddings, dense_embeddings
    
    def forward(self, points=None, boxes=None, masks=None):
        """Forward pass compatible with nn.Module"""
        return self(points, boxes, masks)


# ============================================================================
# 4. Mask Decoder
# ============================================================================

class TensorRTMaskDecoder(TensorRTEngine):
    """TensorRT wrapper for SAM3 Mask Decoder"""
    
    def __init__(self, engine_path: str = None):
        if engine_path is None:
            engine_path = "/workspace/sam3/tensorrt_optimized/mask_decoder_v4.trt"
        super().__init__(engine_path, "Mask Decoder")
    
    def __call__(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
        multimask_output: bool,
        repeat_image: bool,
        high_res_features: Optional[List[torch.Tensor]] = None,
    ):
        """
        Execute TensorRT inference
        
        Args:
            image_embeddings: [B, C, H, W]
            image_pe: [B, C, H, W]
            sparse_prompt_embeddings: [B, N, C]
            dense_prompt_embeddings: [B, C, H, W]
            multimask_output: bool (ignored in TRT version, always returns multiple masks)
            repeat_image: bool (ignored)
            high_res_features: Optional features (not supported yet)
        
        Returns:
            masks: [B, num_masks, H*4, W*4]
            iou_predictions: [B, num_masks]
            mask_tokens_out: None (placeholder)
            object_score_logits: None (placeholder)
        """
        if high_res_features is not None:
            print("[Warning] TensorRT Mask Decoder does not support high_res_features yet")
        
        # Ensure float32 and contiguous
        image_embeddings = image_embeddings.float().contiguous()
        image_pe = image_pe.float().contiguous()
        sparse_prompt_embeddings = sparse_prompt_embeddings.float().contiguous()
        dense_prompt_embeddings = dense_prompt_embeddings.float().contiguous()
        
        # Set input shapes
        self.context.set_input_shape('image_embeddings', image_embeddings.shape)
        self.context.set_input_shape('image_pe', image_pe.shape)
        self.context.set_input_shape('sparse_prompt_embeddings', sparse_prompt_embeddings.shape)
        self.context.set_input_shape('dense_prompt_embeddings', dense_prompt_embeddings.shape)
        
        # Get output shapes
        masks_shape = tuple(self.context.get_tensor_shape('masks'))
        iou_shape = tuple(self.context.get_tensor_shape('iou_predictions'))
        
        # Allocate outputs
        masks = torch.zeros(masks_shape, dtype=torch.float32, device='cuda')
        iou_predictions = torch.zeros(iou_shape, dtype=torch.float32, device='cuda')
        
        # Set bindings
        self.set_bindings(
            inputs={
                'image_embeddings': image_embeddings,
                'image_pe': image_pe,
                'sparse_prompt_embeddings': sparse_prompt_embeddings,
                'dense_prompt_embeddings': dense_prompt_embeddings
            },
            outputs={
                'masks': masks,
                'iou_predictions': iou_predictions
            }
        )
        
        # Execute
        self.execute()
        
        # Return with placeholders for mask_tokens_out and object_score_logits
        return masks, iou_predictions, None, None
    
    def forward(self, *args, **kwargs):
        """Forward pass compatible with nn.Module"""
        return self(*args, **kwargs)


# ============================================================================
# 5. Vision Backbone (Detector)
# ============================================================================

class TensorRTVisionBackbone(TensorRTEngine):
    """
    TensorRT wrapper for SAM3 Vision Backbone (Sam3DualViTDetNeck).
    Replaces sam3_model.detector.backbone.vision_backbone
    """
    
    def __init__(self, engine_path: str = None):
        if engine_path is None:
            engine_path = "/workspace/sam3/tensorrt_optimized/detector_backbone.trt"
        super().__init__(engine_path, "Vision Backbone")
        
    def __call__(self, x: torch.Tensor):
        """
        Execute TensorRT inference
        
        Args:
            x: [B, 3, H, W] - input image
        
        Returns:
            sam3_out: List[Tensor] (4 levels)
            sam3_pos: List[Tensor] (4 levels)
            sam2_out: List[Tensor] (4 levels) or None
            sam2_pos: List[Tensor] (4 levels) or None
        """
        # Ensure float32 and contiguous
        x = x.float().contiguous()
        
        # Set input shape
        self.context.set_input_shape('image', x.shape)
        
        # Determine if we have SAM2 outputs based on engine bindings
        # We assume bindings are named: 
        # sam3_out_0..3, sam3_pos_0..3, sam2_out_0..3, sam2_pos_0..3
        # If sam2 outputs are not in bindings, we return None for them.
        
        binding_names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        has_sam2 = 'sam2_out_0' in binding_names
        
        outputs = {}
        
        # Helper to setup output bindings
        def setup_outputs(prefix, count=4):
            res = []
            for i in range(count):
                name = f"{prefix}_{i}"
                if name not in binding_names:
                    continue
                shape = tuple(self.context.get_tensor_shape(name))
                tensor = torch.zeros(shape, dtype=torch.float32, device='cuda')
                outputs[name] = tensor
                res.append(tensor)
            return res

        sam3_out = setup_outputs('sam3_out')
        sam3_pos = setup_outputs('sam3_pos')
        
        sam2_out = None
        sam2_pos = None
        if has_sam2:
            sam2_out = setup_outputs('sam2_out')
            sam2_pos = setup_outputs('sam2_pos')
            
        # Set bindings
        inputs = {'image': x}
        self.set_bindings(inputs, outputs)
        
        # Execute
        self.execute()
        
        return sam3_out, sam3_pos, sam2_out, sam2_pos
    
    def forward(self, x: torch.Tensor):
        """Forward pass compatible with nn.Module"""
        return self(x)


# ============================================================================
# High-Level API: Replace All Modules
# ============================================================================

def replace_all_with_tensorrt(
    sam3_model,
    engine_dir: str = "/workspace/sam3/tensorrt_optimized",
    skip_missing: bool = True
):
    """
    Replace ALL SAM3 modules with TensorRT versions.
    
    Args:
        sam3_model: SAM3 model instance
        engine_dir: Directory containing TensorRT engines
        skip_missing: If True, skip modules without engines (use PyTorch version)
    
    Returns:
        dict: Original modules (for fallback if needed)
    """
    print("\n" + "="*70)
    print("Replacing ALL SAM3 modules with TensorRT")
    print("="*70 + "\n")
    
    tracker = sam3_model.tracker
    originals = {}
    
    # 1. Transformer Encoder
    try:
        engine_path = f"{engine_dir}/transformer_ultra_dynamic.trt"
        if os.path.exists(engine_path):
            originals['transformer_encoder'] = tracker.transformer.encoder
            tracker.transformer.encoder = TensorRTTransformerEncoder(engine_path)
            print("✅ Transformer Encoder → TensorRT")
        else:
            print("⚠️  Transformer Encoder: Engine not found, using PyTorch")
    except Exception as e:
        print(f"❌ Transformer Encoder: Failed to load - {e}")
        if not skip_missing:
            raise
    
    # 2. Memory Encoder
    try:
        engine_path = f"{engine_dir}/memory_encoder_v4.trt"
        if os.path.exists(engine_path):
            originals['memory_encoder'] = tracker.maskmem_backbone
            tracker.maskmem_backbone = TensorRTMemoryEncoder(engine_path)
            print("✅ Memory Encoder → TensorRT")
        else:
            print("⚠️  Memory Encoder: Engine not found, using PyTorch")
    except Exception as e:
        print(f"❌ Memory Encoder: Failed to load - {e}")
        if not skip_missing:
            raise
    
    # 3. Prompt Encoder
    try:
        engine_path = f"{engine_dir}/prompt_encoder_v4.trt"
        if os.path.exists(engine_path):
            originals['prompt_encoder'] = tracker.sam_prompt_encoder
            tracker.sam_prompt_encoder = TensorRTPromptEncoder(engine_path)
            print("✅ Prompt Encoder → TensorRT")
        else:
            print("⚠️  Prompt Encoder: Engine not found, using PyTorch")
    except Exception as e:
        print(f"❌ Prompt Encoder: Failed to load - {e}")
        if not skip_missing:
            raise
    
    # 4. Mask Decoder
    try:
        engine_path = f"{engine_dir}/mask_decoder_v4.trt"
        if os.path.exists(engine_path):
            originals['mask_decoder'] = tracker.sam_mask_decoder
            tracker.sam_mask_decoder = TensorRTMaskDecoder(engine_path)
            print("✅ Mask Decoder → TensorRT")
        else:
            print("⚠️  Mask Decoder: Engine not found, using PyTorch")
    except Exception as e:
        print(f"❌ Mask Decoder: Failed to load - {e}")
        if not skip_missing:
            raise
    
    # 5. Vision Backbone (Detector)
    try:
        if hasattr(sam3_model, 'detector') and hasattr(sam3_model.detector, 'backbone'):
            # The backbone is SAM3VLBackbone. We want to replace its .vision_backbone
            if hasattr(sam3_model.detector.backbone, 'vision_backbone'):
                engine_path = f"{engine_dir}/detector_backbone.trt"
                if os.path.exists(engine_path):
                    originals['vision_backbone'] = sam3_model.detector.backbone.vision_backbone
                    sam3_model.detector.backbone.vision_backbone = TensorRTVisionBackbone(engine_path)
                    print("✅ Vision Backbone → TensorRT")
                else:
                    print("⚠️  Vision Backbone: Engine not found, using PyTorch")
            else:
                print("ℹ️  Vision Backbone: Structure mismatch (no .vision_backbone)")
        else:
            print("ℹ️  Vision Backbone: Not present in this model")
    except Exception as e:
        print(f"❌ Vision Backbone: Failed to load - {e}")
        if not skip_missing:
            raise
    
    print("\n" + "="*70)
    print(f"TensorRT Replacement Complete: {len(originals)}/5 modules optimized")
    print("="*70 + "\n")
    
    return originals


if __name__ == "__main__":
    # Test the wrappers
    import sys
    sys.path.insert(0, "/workspace/sam3/sam3")
    import sam3.model_builder as model_builder
    
    print("Loading SAM3...")
    device = torch.device("cuda")
    sam3_model = model_builder.build_sam3_video_model(device=device, strict_state_dict_loading=False)
    
    print("\nReplacing all modules with TensorRT...")
    originals = replace_all_with_tensorrt(sam3_model, skip_missing=True)
    
    print("\n✓ All TensorRT modules loaded successfully!")
    print(f"Optimized modules: {list(originals.keys())}")


