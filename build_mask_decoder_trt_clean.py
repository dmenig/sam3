
import torch
import torch.nn as nn
import torch.nn.functional as F
import tensorrt as trt
import os
import sys
import math
from typing import List, Optional, Tuple

sys.path.append("/home/veesion/sam3")
from sam3.sam.mask_decoder import MaskDecoder
from sam3.sam.transformer import TwoWayTransformer, Attention

# --- Patching for Attention ---
class PatchedAttention(nn.Module):
    def __init__(self, original_attn):
        super().__init__()
        self.q_proj = original_attn.q_proj
        self.k_proj = original_attn.k_proj
        self.v_proj = original_attn.v_proj
        self.out_proj = original_attn.out_proj
        self.embedding_dim = original_attn.embedding_dim
        self.num_heads = original_attn.num_heads
        self.downsample_rate = getattr(original_attn, 'downsample_rate', 1)
        self.internal_embs = getattr(original_attn, 'internal_embs', None)

    def _separate_heads(self, x: torch.Tensor, num_heads: int) -> torch.Tensor:
        b, n, c = x.shape
        x = x.reshape(b, n, num_heads, c // num_heads)
        return x.permute(0, 2, 1, 3)  # B x N_heads x N_tokens x C_per_head

    def _recombine_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, n_heads, n_tokens, c_per_head = x.shape
        x = x.permute(0, 2, 1, 3)
        return x.reshape(b, n_tokens, n_heads * c_per_head)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(q)
        k = self.k_proj(k)
        v = self.v_proj(v)
        q = self._separate_heads(q, self.num_heads)
        k = self._separate_heads(k, self.num_heads)
        v = self._separate_heads(v, self.num_heads)
        _, _, _, c_per_head = q.shape
        attn = q @ k.permute(0, 1, 3, 2)
        attn = attn / math.sqrt(c_per_head)
        attn = torch.softmax(attn, dim=-1)
        out = attn @ v
        out = self._recombine_heads(out)
        out = self.out_proj(out)
        return out

def patch_attention_recursive(module):
    for name, child in list(module.named_children()):
        if isinstance(child, Attention):
            new_attn = PatchedAttention(child)
            setattr(module, name, new_attn)
        else:
            patch_attention_recursive(child)

# --- Patching MaskDecoder.predict_masks ---
def patched_predict_masks(
    self,
    image_embeddings: torch.Tensor,
    image_pe: torch.Tensor,
    sparse_prompt_embeddings: torch.Tensor,
    dense_prompt_embeddings: torch.Tensor,
    repeat_image: bool,
    high_res_features: Optional[List[torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Concatenate output tokens
    s = 0
    if self.pred_obj_scores:
        output_tokens = torch.cat(
            [
                self.obj_score_token.weight,
                self.iou_token.weight,
                self.mask_tokens.weight,
            ],
            dim=0,
        )
        s = 1
    else:
        output_tokens = torch.cat(
            [self.iou_token.weight, self.mask_tokens.weight], dim=0
        )
    output_tokens = output_tokens.unsqueeze(0).expand(
        sparse_prompt_embeddings.size(0), -1, -1
    )
    tokens = torch.cat((output_tokens, sparse_prompt_embeddings), dim=1)

    # Expand per-image data in batch direction to be per-mask
    if repeat_image:
        src = torch.repeat_interleave(image_embeddings, tokens.shape[0], dim=0)
    else:
        # assert image_embeddings.shape[0] == tokens.shape[0] # Skip assert for tracing
        src = image_embeddings
    
    src = src + dense_prompt_embeddings
    
    # assert image_pe.size(0) == 1 # Skip assert
    
    # PATCH: Use expand instead of repeat_interleave for image_pe
    # pos_src = torch.repeat_interleave(image_pe, tokens.shape[0], dim=0)
    pos_src = image_pe.expand(tokens.shape[0], -1, -1, -1)
    
    b, c, h, w = src.shape

    # Run the transformer
    hs, src = self.transformer(src, pos_src, tokens)
    iou_token_out = hs[:, s, :]
    mask_tokens_out = hs[:, s + 1 : (s + 1 + self.num_mask_tokens), :]

    # Upscale mask embeddings and predict masks using the mask tokens
    src = src.transpose(1, 2).view(b, c, h, w)
    if not self.use_high_res_features:
        upscaled_embedding = self.output_upscaling(src)
    else:
        dc1, ln1, act1, dc2, act2 = self.output_upscaling
        feat_s0, feat_s1 = high_res_features
        upscaled_embedding = act1(ln1(dc1(src) + feat_s1))
        upscaled_embedding = act2(dc2(upscaled_embedding) + feat_s0)

    hyper_in_list: List[torch.Tensor] = []
    for i in range(self.num_mask_tokens):
        hyper_in_list.append(
            self.output_hypernetworks_mlps[i](mask_tokens_out[:, i, :])
        )
    hyper_in = torch.stack(hyper_in_list, dim=1)
    b, c, h, w = upscaled_embedding.shape
    masks = (hyper_in @ upscaled_embedding.view(b, c, h * w)).view(b, -1, h, w)

    # Generate mask quality predictions
    iou_pred = self.iou_prediction_head(iou_token_out)
    if self.pred_obj_scores:
        # assert s == 1
        object_score_logits = self.pred_obj_score_head(hs[:, 0, :])
    else:
        object_score_logits = 10.0 * iou_pred.new_ones(iou_pred.shape[0], 1)

    return masks, iou_pred, mask_tokens_out, object_score_logits

class Wrapper(nn.Module):
    def __init__(self, mask_decoder):
        super().__init__()
        self.mask_decoder = mask_decoder
        
    def forward(self, image_embeddings, image_pe, sparse_prompt_embeddings, dense_prompt_embeddings, feat_s0, feat_s1):
        high_res_features = [feat_s0, feat_s1]
        return self.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_prompt_embeddings,
            dense_prompt_embeddings=dense_prompt_embeddings,
            multimask_output=True,
            repeat_image=False,
            high_res_features=high_res_features
        )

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
    
    profile.set_shape('image_embeddings', (B, 256, 64, 64), (B, 256, 64, 64), (B, 256, 64, 64))
    profile.set_shape('image_pe', (B, 256, 64, 64), (B, 256, 64, 64), (B, 256, 64, 64))
    profile.set_shape('sparse_prompt_embeddings', (B, 1, 256), (B, 5, 256), (B, 50, 256))
    profile.set_shape('dense_prompt_embeddings', (B, 256, 64, 64), (B, 256, 64, 64), (B, 256, 64, 64))
    profile.set_shape('feat_s0', (B, 32, 256, 256), (B, 32, 256, 256), (B, 32, 256, 256))
    profile.set_shape('feat_s1', (B, 64, 128, 128), (B, 64, 128, 128), (B, 64, 128, 128))
    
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
    data = torch.load("mask_decoder_weights.pt", map_location='cpu')
    state_dict = data['state_dict']
    config = data['config']
    
    if any("pred_obj_score_head.layers" in k for k in state_dict.keys()):
        print("Inferred pred_obj_scores_mlp=True from state_dict keys")
        config['pred_obj_scores_mlp'] = True
    else:
        config['pred_obj_scores_mlp'] = False
    
    print(f"Config: {config}")
    
    mask_decoder = MaskDecoder(
        transformer_dim=config['transformer_dim'],
        transformer=TwoWayTransformer(
            depth=2,
            embedding_dim=config['transformer_dim'],
            mlp_dim=2048,
            num_heads=8,
        ),
        num_multimask_outputs=config['num_multimask_outputs'],
        activation=nn.GELU,
        iou_head_depth=config['iou_head_depth'],
        iou_head_hidden_dim=config['iou_head_hidden_dim'],
        pred_obj_scores=config.get('pred_obj_scores', False),
        use_high_res_features=config.get('use_high_res_features', False),
        pred_obj_scores_mlp=config.get('pred_obj_scores_mlp', False),
    )
    
    print("Loading state dict...")
    mask_decoder.load_state_dict(state_dict)
    mask_decoder.eval().cuda()
    
    print("Patching model for TensorRT...")
    patch_attention_recursive(mask_decoder)
    # Apply method patch
    import types
    mask_decoder.predict_masks = types.MethodType(patched_predict_masks, mask_decoder)
    
    mask_decoder.cuda()
    
    print("Exporting to ONNX...")
    wrapper = Wrapper(mask_decoder)
    
    B = 1
    image_embeddings = torch.randn(B, 256, 64, 64, device='cuda')
    image_pe = torch.randn(B, 256, 64, 64, device='cuda')
    sparse_prompt_embeddings = torch.randn(B, 2, 256, device='cuda')
    dense_prompt_embeddings = torch.randn(B, 256, 64, 64, device='cuda')
    feat_s0 = torch.randn(B, 32, 256, 256, device='cuda')
    feat_s1 = torch.randn(B, 64, 128, 128, device='cuda')
    
    onnx_file = "mask_decoder_clean.onnx"
    engine_file = "/workspace/sam3/tensorrt_optimized/mask_decoder_v4.trt"
    
    torch.onnx.export(wrapper, (image_embeddings, image_pe, sparse_prompt_embeddings, dense_prompt_embeddings, feat_s0, feat_s1), 
                    onnx_file,
                    input_names=['image_embeddings', 'image_pe', 'sparse_prompt_embeddings', 'dense_prompt_embeddings', 'feat_s0', 'feat_s1'], 
                    output_names=['masks', 'iou_predictions', 'sam_tokens', 'object_score_logits'],
                    dynamic_axes={
                        'sparse_prompt_embeddings': {1: 'num_points'},
                        'masks': {2: 'h', 3: 'w'} 
                    },
                    opset_version=18, do_constant_folding=True, verbose=False)
    
    print("Building TensorRT Engine...")
    if build_trt_engine(onnx_file, engine_file):
        print(f"✅ BUILD SUCCESS! Engine saved to {engine_file}")
    else:
        print("❌ BUILD FAILED")

if __name__ == "__main__":
    run_build()
