
import torch
import os
import sys
import sam3.model_builder as model_builder

def extract_weights():
    print("Loading SAM3 Video Model to extract weights...")
    device = torch.device("cpu")
    sam3_model = model_builder.build_sam3_video_model(device=device, strict_state_dict_loading=False)
    
    # 1. Memory Encoder (Already done, but repeating for completeness)
    print("\nExtracting Memory Encoder...")
    memory_encoder = sam3_model.tracker.maskmem_backbone
    mem_state = memory_encoder.state_dict()
    mem_config = {
        'out_dim': -1,
        'pos_feats': memory_encoder.position_encoding.num_pos_feats
    }
    if hasattr(memory_encoder, 'out_proj'):
        if isinstance(memory_encoder.out_proj, torch.nn.Conv2d):
            mem_config['out_dim'] = memory_encoder.out_proj.out_channels
        elif isinstance(memory_encoder.out_proj, torch.nn.Identity):
            mem_config['out_dim'] = 256
    torch.save({'state_dict': mem_state, 'config': mem_config}, "memory_encoder_weights.pt")
    
    # 2. Prompt Encoder
    print("\nExtracting Prompt Encoder...")
    # Adjust attribute names based on AttributeError
    prompt_encoder = getattr(sam3_model.tracker, 'prompt_encoder', None)
    if prompt_encoder is None:
        prompt_encoder = getattr(sam3_model.tracker, 'sam_prompt_encoder', None)
    
    if prompt_encoder is None:
        print(f"Attributes: {dir(sam3_model.tracker)}")
        raise AttributeError("Could not find prompt_encoder or sam_prompt_encoder")
        
    prompt_state = prompt_encoder.state_dict()
    # Get config if needed (usually standard SAM)
    prompt_config = {
        'embed_dim': prompt_encoder.embed_dim,
        'image_embedding_size': prompt_encoder.image_embedding_size,
        'input_image_size': prompt_encoder.input_image_size,
        'mask_in_chans': getattr(prompt_encoder, 'mask_in_chans', 16),
    }
    torch.save({'state_dict': prompt_state, 'config': prompt_config}, "prompt_encoder_weights.pt")
    
    # 3. Mask Decoder
    print("\nExtracting Mask Decoder...")
    mask_decoder = getattr(sam3_model.tracker, 'mask_decoder', None)
    if mask_decoder is None:
        mask_decoder = getattr(sam3_model.tracker, 'sam_mask_decoder', None)
        
    if mask_decoder is None:
         raise AttributeError("Could not find mask_decoder or sam_mask_decoder")

    decoder_state = mask_decoder.state_dict()
    
    # Safe access to MLP properties
    iou_head = mask_decoder.iou_prediction_head
    iou_depth = getattr(iou_head, 'depth', 3) # Default 3
    iou_hidden = getattr(iou_head, 'hidden_dim', 256) # Default 256
    
    # Try to deduce if attributes missing
    if not hasattr(iou_head, 'depth') and hasattr(iou_head, 'layers'):
         # Example: Linear -> GELU -> Linear -> GELU -> Linear
         # Depth usually refers to number of Linear layers
         linear_count = sum(1 for m in iou_head.layers if isinstance(m, torch.nn.Linear))
         iou_depth = linear_count
         
         if len(iou_head.layers) > 0 and isinstance(iou_head.layers[0], torch.nn.Linear):
             iou_hidden = iou_head.layers[0].out_features

    decoder_config = {
        'transformer_dim': mask_decoder.transformer_dim,
        'num_multimask_outputs': mask_decoder.num_multimask_outputs,
        'activation': "gelu", # Default
        'iou_head_depth': iou_depth,
        'iou_head_hidden_dim': iou_hidden,
        'pred_obj_scores': getattr(mask_decoder, 'pred_obj_scores', False),
        'use_high_res_features': getattr(mask_decoder, 'use_high_res_features', False),
        'pred_obj_scores_mlp': getattr(mask_decoder, 'pred_obj_scores_mlp', False),
    }
    torch.save({'state_dict': decoder_state, 'config': decoder_config}, "mask_decoder_weights.pt")
    
    print("\nAll weights extracted successfully.")

if __name__ == "__main__":
    extract_weights()

