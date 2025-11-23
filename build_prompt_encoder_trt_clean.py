
import torch
import torch.nn as nn
import tensorrt as trt
import os
import sys

sys.path.append("/home/veesion/sam3")
from sam3.sam.prompt_encoder import PromptEncoder

class Wrapper(nn.Module):
    def __init__(self, prompt_encoder):
        super().__init__()
        self.prompt_encoder = prompt_encoder
        
    def forward(self, point_coords, point_labels, boxes, masks, has_mask_input):
        points = None
        # We pass points as tuple if coordinates are provided.
        # Even if size is 0, we pass it, so PromptEncoder runs its logic (which handles empty).
        points = (point_coords, point_labels)
        
        # For masks, if has_mask_input is False (0), we pass None.
        # has_mask_input comes as a tensor (float or int).
        masks_in = None
        if has_mask_input > 0.5:
            masks_in = masks
            
        return self.prompt_encoder(points=points, boxes=boxes, masks=masks_in)

def patched_embed_boxes(self, boxes):
    boxes = boxes + 0.5  # Shift to center of pixel
    coords = boxes.reshape(-1, 2, 2)
    corner_embedding = self.pe_layer.forward_with_coords(coords, self.input_image_size)
    corner_embedding[:, 0, :] += self.point_embeddings[2].weight
    corner_embedding[:, 1, :] += self.point_embeddings[3].weight
    # PATCH: Reshape back to (B, N, embed_dim)
    return corner_embedding.reshape(boxes.shape[0], -1, self.embed_dim)

def build_trt_engine(onnx_path, engine_path):
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            print(f"    ERROR: {parser.get_error(0)}")
            return False
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 * (1 << 30))
    config.set_flag(trt.BuilderFlag.FP16)
    
    profile = builder.create_optimization_profile()
    B = 1
    
    profile.set_shape('point_coords', (B, 0, 2), (B, 5, 2), (B, 50, 2))
    profile.set_shape('point_labels', (B, 0), (B, 5), (B, 50))
    profile.set_shape('boxes', (B, 0, 4), (B, 5, 4), (B, 50, 4))
    # masks is always passed as (B, 1, 256, 256) dummy or real.
    profile.set_shape('masks', (B, 1, 256, 256), (B, 1, 256, 256), (B, 1, 256, 256))
    # has_mask_input is scalar (1)
    profile.set_shape('has_mask_input', (1,), (1,), (1,))
    
    config.add_optimization_profile(profile)
    
    try:
        serialized_engine = builder.build_serialized_network(network, config)
        if serialized_engine is None:
            return False
        with open(engine_path, 'wb') as f:
            f.write(serialized_engine)
        return True
    except Exception as e:
        print(f"Build exception: {e}")
        return False

def run_build():
    print("Loading extracted weights...")
    data = torch.load("prompt_encoder_weights.pt", map_location='cpu')
    state_dict = data['state_dict']
    config = data['config']
    
    print(f"Config: {config}")
    
    prompt_encoder = PromptEncoder(
        embed_dim=config['embed_dim'],
        image_embedding_size=config['image_embedding_size'],
        input_image_size=config['input_image_size'],
        mask_in_chans=config['mask_in_chans'],
    )
    
    print("Loading state dict...")
    prompt_encoder.load_state_dict(state_dict)
    prompt_encoder.eval().cuda()
    
    # Apply patch
    import types
    prompt_encoder._embed_boxes = types.MethodType(patched_embed_boxes, prompt_encoder)
    
    print("Exporting to ONNX...")
    wrapper = Wrapper(prompt_encoder)
    
    B = 1
    point_coords = torch.randn(B, 5, 2, device='cuda')
    point_labels = torch.randint(0, 2, (B, 5), device='cuda').float() # Float?
    # TRT warning said "Make sure input point_labels has Int64 binding."
    # Torch ONNX exporter usually infers type. If I pass float, it exports float input.
    # PromptEncoder internally uses it for embedding index, so it likely casts to long.
    # I should pass long to be clean.
    point_labels = point_labels.long()
    
    boxes = torch.randn(B, 2, 4, device='cuda')
    masks = torch.randn(B, 1, 256, 256, device='cuda')
    has_mask_input = torch.tensor([1.0], device='cuda')
    
    onnx_file = "prompt_encoder_clean.onnx"
    engine_file = "/workspace/sam3/tensorrt_optimized/prompt_encoder_v4.trt"
    
    torch.onnx.export(wrapper, (point_coords, point_labels, boxes, masks, has_mask_input), 
                    onnx_file,
                    input_names=['point_coords', 'point_labels', 'boxes', 'masks', 'has_mask_input'], 
                    output_names=['sparse_embeddings', 'dense_embeddings'],
                    dynamic_axes={
                        'point_coords': {1: 'num_points'},
                        'point_labels': {1: 'num_points'},
                        'boxes': {1: 'num_boxes'},
                        # masks fixed
                    },
                    opset_version=18, do_constant_folding=True, verbose=False)
    
    print("Building TensorRT Engine...")
    if build_trt_engine(onnx_file, engine_file):
        print(f"✅ BUILD SUCCESS! Engine saved to {engine_file}")
    else:
        print("❌ BUILD FAILED")

if __name__ == "__main__":
    run_build()
