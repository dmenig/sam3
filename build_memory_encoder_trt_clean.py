
import torch
import torch.nn as nn
import tensorrt as trt
import os
import sys

sys.path.append("/home/veesion/sam3")
from sam3.model.memory import SimpleMaskEncoder, SimpleMaskDownSampler, CXBlock, SimpleFuser
from sam3.model.model_misc import LayerNorm2d
from sam3.model.position_encoding import PositionEmbeddingSine

# --- TensorRT Compatible Replacements ---
class TensorRTLayerNorm(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(num_channels, eps=eps)
    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)
        return x

class TensorRTCompatibleCXBlock(nn.Module):
    def __init__(self, dim, kernel_size=7, padding=3, layer_scale_init_value=1e-6, use_dwconv=True):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=padding, groups=dim if use_dwconv else 1)
        self.norm = TensorRTLayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Conv2d(dim, 4 * dim, kernel_size=1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(4 * dim, dim, kernel_size=1)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim, 1, 1)), requires_grad=True) if layer_scale_init_value > 0 else None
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

def replace_recursive(module):
    for name, child in list(module.named_children()):
        if isinstance(child, LayerNorm2d):
            new_norm = TensorRTLayerNorm(child.weight.shape[0], child.eps)
            new_norm.norm.weight = child.weight
            new_norm.norm.bias = child.bias
            setattr(module, name, new_norm)
        elif isinstance(child, CXBlock):
            new_block = TensorRTCompatibleCXBlock(
                child.dwconv.out_channels, child.dwconv.kernel_size[0], child.dwconv.padding[0], 1e-6,
                use_dwconv=(child.dwconv.groups == child.dwconv.out_channels)
            )
            # Copy weights
            new_block.dwconv.weight = child.dwconv.weight
            new_block.dwconv.bias = child.dwconv.bias
            new_block.norm.norm.weight = child.norm.weight
            new_block.norm.norm.bias = child.norm.bias
            
            # Reshape Linear weights (out, in) -> Conv2d weights (out, in, 1, 1)
            new_block.pwconv1.weight.data = child.pwconv1.weight.data.reshape(child.pwconv1.weight.shape[0], child.pwconv1.weight.shape[1], 1, 1)
            new_block.pwconv1.bias = child.pwconv1.bias
            
            new_block.pwconv2.weight.data = child.pwconv2.weight.data.reshape(child.pwconv2.weight.shape[0], child.pwconv2.weight.shape[1], 1, 1)
            new_block.pwconv2.bias = child.pwconv2.bias
            
            if child.gamma is not None:
                 # Reshape gamma from (dim) to (dim, 1, 1)
                 new_block.gamma.data = child.gamma.data.reshape(child.dwconv.out_channels, 1, 1)
            
            setattr(module, name, new_block)
        else:
            replace_recursive(child)

class Wrapper(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
    def forward(self, pix_feat, masks):
        result = self.backbone(pix_feat=pix_feat, masks=masks, skip_mask_sigmoid=False)
        return result['vision_features']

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
    B, C = 1, 256
    profile.set_shape('pix_feat', (B,C,36,36), (B,C,72,72), (B,C,144,144))
    profile.set_shape('masks', (B,1,576,576), (B,1,1152,1152), (B,1,2304,2304))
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
    data = torch.load("memory_encoder_weights.pt", map_location='cpu')
    state_dict = data['state_dict']
    config = data['config']
    
    print(f"Config: {config}")
    
    # Construct Model
    mask_downsampler = SimpleMaskDownSampler(embed_dim=256, kernel_size=3, stride=2, padding=1, total_stride=16, interpol_size=None)
    cx_block = CXBlock(dim=256, kernel_size=7, padding=3)
    fuser = SimpleFuser(cx_block, num_layers=2)
    pos_enc = PositionEmbeddingSine(num_pos_feats=config['pos_feats'])
    
    model = SimpleMaskEncoder(out_dim=config['out_dim'], mask_downsampler=mask_downsampler, fuser=fuser, position_encoding=pos_enc, in_dim=256)
    
    print("Loading state dict...")
    model.load_state_dict(state_dict)
    model.eval().cuda()
    
    print("Patching model for TensorRT...")
    replace_recursive(model)
    model.position_encoding.cache = {} 
    model.cuda()
    
    print("Exporting to ONNX...")
    wrapper = Wrapper(model)
    B, C, H, W = 1, 256, 72, 72
    pix_feat = torch.randn(B, C, H, W, device='cuda')
    masks = torch.randn(B, 1, 1152, 1152, device='cuda')
    
    onnx_file = "memory_encoder_clean.onnx"
    engine_file = "/workspace/sam3/tensorrt_optimized/memory_encoder_v4.trt"
    
    torch.onnx.export(wrapper, (pix_feat, masks), onnx_file,
                    input_names=['pix_feat', 'masks'], output_names=['vision_features'],
                    dynamic_axes={'pix_feat': {0:'batch', 2:'h', 3:'w'}, 'masks': {0:'batch', 2:'mh', 3:'mw'}},
                    opset_version=18, do_constant_folding=True, verbose=False)
    
    print("Building TensorRT Engine...")
    if build_trt_engine(onnx_file, engine_file):
        print(f"✅ BUILD SUCCESS! Engine saved to {engine_file}")
    else:
        print("❌ BUILD FAILED")

if __name__ == "__main__":
    run_build()

