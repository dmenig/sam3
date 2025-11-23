"""
Simple TensorRT Encoder Wrapper for SAM3

This wrapper replaces the PyTorch transformer encoder with TensorRT for speedup.
"""

import torch
import torch.nn as nn
import tensorrt as trt
import numpy as np


class TensorRTEncoder(nn.Module):
    """Drop-in replacement for SAM3's transformer encoder using TensorRT."""
    
    def __init__(self, engine_path="/workspace/sam3/tensorrt_optimized/transformer_ultra_dynamic.trt"):
        super().__init__()
        print(f"[TensorRT] Loading engine from {engine_path}...")
        
        # Load TensorRT engine
        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, 'rb') as f:
            runtime = trt.Runtime(TRT_LOGGER)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        
        if self.engine is None:
            raise RuntimeError("Failed to load TensorRT engine")
        
        self.context = self.engine.create_execution_context()
        print(f"[TensorRT] Engine loaded successfully")
    
    def forward(self, src, src_pos, prompt, prompt_pos, src_key_padding_mask=None):
        """Forward pass compatible with nn.Module."""
        return self(src, src_pos, prompt, prompt_pos, src_key_padding_mask)
    
    def __call__(self, src, src_pos, prompt, prompt_pos, src_key_padding_mask=None):
        """Execute TensorRT inference with same interface as PyTorch encoder."""
        
        batch_size = src.shape[1]
        src_seq = src.shape[0]
        prompt_seq = prompt.shape[0]
        
        # Ensure float32 dtype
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
        
        # Set tensor addresses (direct GPU memory, no copying)
        self.context.set_tensor_address('src', src.data_ptr())
        self.context.set_tensor_address('src_pos', src_pos.data_ptr())
        self.context.set_tensor_address('prompt', prompt.data_ptr())
        self.context.set_tensor_address('prompt_pos', prompt_pos.data_ptr())
        self.context.set_tensor_address('output', output.data_ptr())
        
        # Execute inference
        self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        
        # Return in same format as PyTorch encoder
        return {"memory": output}


def replace_encoder_with_tensorrt(sam3_tracker, engine_path=None):
    """
    Replace SAM3 tracker's encoder with TensorRT version.
    
    Args:
        sam3_tracker: SAM3 tracker object
        engine_path: Path to TensorRT engine (default: auto-detect)
    
    Returns:
        Original encoder (for fallback if needed)
    """
    import os
    
    if engine_path is None:
        # Try to find engine in common locations
        candidates = [
            "/workspace/sam3/tensorrt_optimized/transformer_ultra_dynamic.trt",
            "/home/veesion/sam3/tensorrt_optimized/transformer_ultra_dynamic.trt",
            "/tmp/transformer_ultra_dynamic.trt",
        ]
        for path in candidates:
            if os.path.exists(path):
                engine_path = path
                break
        
        if engine_path is None:
            raise FileNotFoundError("TensorRT engine not found. Please build it first.")
    
    # Save original encoder
    original_encoder = sam3_tracker.transformer.encoder
    
    # Replace with TensorRT version
    sam3_tracker.transformer.encoder = TensorRTEncoder(engine_path)
    
    print("[TensorRT] Successfully replaced encoder")
    return original_encoder


if __name__ == "__main__":
    # Test the wrapper
    import sys
    sys.path.insert(0, "/workspace/sam3/sam3")
    import sam3.model_builder as model_builder
    
    print("Loading SAM3...")
    device = torch.device("cuda")
    sam3_model = model_builder.build_sam3_video_model(device=device, strict_state_dict_loading=False)
    
    print("\nReplacing encoder with TensorRT...")
    original_encoder = replace_encoder_with_tensorrt(sam3_model.tracker)
    
    print("\nTesting TensorRT encoder...")
    src = torch.randn(5184, 1, 256, device='cuda')
    src_pos = torch.randn(5184, 1, 256, device='cuda')
    prompt = torch.randn(4096, 1, 64, device='cuda')
    prompt_pos = torch.randn(4096, 1, 64, device='cuda')
    
    with torch.no_grad():
        output = sam3_model.tracker.transformer.encoder(src, src_pos, prompt, prompt_pos)
        print(f"✓ TensorRT output shape: {output['memory'].shape}")
    
    print("\n✓ TensorRT encoder is working!")

