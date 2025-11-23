"""
Track ALL bag tracks - one prompt per track at its best frame.

For each detected bag track:
1. Find the best (highest confidence) frame for that track
2. Track that bag bidirectionally through the video with SAM3
3. Output a single video with all tracked bags in different colors
"""

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import cv2
import os
import sys
from tqdm import tqdm
from collections import defaultdict
from scipy.optimize import linear_sum_assignment

# Add paths
sys.path.insert(0, "/home/veesion/Bag-detector/D-FINE")
sys.path.insert(0, "/home/veesion/sam3/sam3")

from src.core import YAMLConfig
import torchvision.transforms as T
from model_builder import build_sam3_video_model


# Bag class names
BAG_CLASS_NAMES = {
    0: "Backpack", 1: "Handbag", 2: "Tote Bag", 3: "Banana Bag / Satchel",
    4: "Shopping Cart Bag", 5: "Shopping Basket", 6: "Grocery Bag",
    7: "Fruit and Vegetable Bag", 8: "Sports Bag", 9: "Cooler Bag",
    10: "Shop's Grocery Cart", 11: "Travelling Bag", 12: "Shop's trolley"
}


class BagDetectorModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.model = cfg.model.deploy()
        self.postprocessor = cfg.postprocessor.deploy()

    def forward(self, images, orig_target_sizes):
        outputs = self.model(images)
        outputs = self.postprocessor(outputs, orig_target_sizes)
        return outputs


def load_bag_detector(config_path, checkpoint_path, device="cpu"):
    cfg = YAMLConfig(config_path, resume=checkpoint_path)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("ema", checkpoint).get("module", checkpoint.get("model"))
    cfg.model.load_state_dict(state)
    return BagDetectorModel(cfg).to(device)


def compute_iou(box1, box2):
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    inter_x_min, inter_y_min = max(x1_min, x2_min), max(y1_min, y2_min)
    inter_x_max, inter_y_max = min(x1_max, x2_max), min(y1_max, y2_max)
    if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
        return 0.0
    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def fuse_overlapping_tracks(tracks, iou_threshold=0.7):
    """Merge tracks that have high spatial overlap (same object tracked multiple times)."""
    if len(tracks) <= 1:
        return tracks
    
    # Build track temporal ranges and compute average positions
    track_info = {}
    for tid, track_data in tracks.items():
        frames = [det[0] for det in track_data]
        boxes = [det[1] for det in track_data]
        track_info[tid] = {
            'frames': set(frames),
            'frame_range': (min(frames), max(frames)),
            'boxes': boxes,
            'data': track_data
        }
    
    # Find pairs to merge based on high IOU overlap
    track_ids = list(tracks.keys())
    merged_groups = []  # Groups of track IDs that should be merged
    
    for i in range(len(track_ids)):
        for j in range(i + 1, len(track_ids)):
            tid1, tid2 = track_ids[i], track_ids[j]
            
            # Check temporal overlap
            range1 = track_info[tid1]['frame_range']
            range2 = track_info[tid2]['frame_range']
            temporal_overlap = max(0, min(range1[1], range2[1]) - max(range1[0], range2[0]))
            
            if temporal_overlap > 0:
                # Compute average IOU over overlapping frames
                frames1 = track_info[tid1]['frames']
                frames2 = track_info[tid2]['frames']
                common_frames = frames1.intersection(frames2)
                
                if common_frames:
                    # Get boxes for common frames
                    data1 = {det[0]: det[1] for det in track_info[tid1]['data']}
                    data2 = {det[0]: det[1] for det in track_info[tid2]['data']}
                    
                    ious = [compute_iou(data1[f], data2[f]) for f in common_frames]
                    avg_iou = sum(ious) / len(ious)
                    
                    if avg_iou >= iou_threshold:
                        # These tracks should be merged
                        # Find if either is already in a group
                        found_group = None
                        for group in merged_groups:
                            if tid1 in group or tid2 in group:
                                found_group = group
                                break
                        
                        if found_group:
                            found_group.add(tid1)
                            found_group.add(tid2)
                        else:
                            merged_groups.append({tid1, tid2})
    
    # Merge tracks in each group
    fused_tracks = {}
    merged_tids = set()
    
    for group in merged_groups:
        # Merge all tracks in this group
        merged_data = []
        for tid in group:
            merged_data.extend(track_info[tid]['data'])
            merged_tids.add(tid)
        
        # Sort by frame and remove duplicates (keep highest score per frame)
        frame_best = {}
        for frame_idx, box, score, label in merged_data:
            if frame_idx not in frame_best or score > frame_best[frame_idx][2]:
                frame_best[frame_idx] = (frame_idx, box, score, label)
        
        # Use the first track ID in the group as the merged ID
        merged_tid = min(group)
        fused_tracks[merged_tid] = sorted(frame_best.values(), key=lambda x: x[0])
    
    # Add unmerged tracks
    for tid, info in track_info.items():
        if tid not in merged_tids:
            fused_tracks[tid] = info['data']
    
    return fused_tracks


def detect_and_track_bags(model, video_path, device, conf_thresh=0.6, iou_thresh=0.3, min_track_duration_sec=2.0):
    """Detect bags and group into tracks. Every track gets a representative prompt."""
    
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    img_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    img_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0  # Default to 30 if not available
    min_detections = max(2, int(fps * min_track_duration_sec))  # At least 2 frames
    
    print(f"Step 1: Detecting bags and grouping into tracks (conf_thresh={conf_thresh}, min_duration={min_track_duration_sec}s = {min_detections} frames @ {fps:.1f}fps)...")
    transforms = T.Compose([T.Resize((960, 960)), T.ToTensor()])
    
    detections_per_frame = {}
    all_frames = []
    
    for frame_idx in tqdm(range(total_frames), desc="Detecting bags"):
        ret, frame = cap.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        all_frames.append(frame_rgb)
        
        frame_pil = Image.fromarray(frame_rgb)
        w, h = frame_pil.size
        orig_size = torch.tensor([[w, h]], dtype=torch.float32, device=device)
        img_tensor = transforms(frame_pil).unsqueeze(0).to(device)
        
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=torch.cuda.is_available(), dtype=torch.float16):
            labels, boxes, scores = model(img_tensor, orig_size)
        
        frame_detections = []
        for i in range(len(labels[0])):
            score = scores[0][i].item()
            if score >= conf_thresh:
                box = boxes[0][i].cpu().numpy().tolist()
                label = int(labels[0][i].item())
                frame_detections.append((box, score, label))
        if frame_detections:
            detections_per_frame[frame_idx] = frame_detections
    
    cap.release()
    print(f"✓ Detected bags in {len(detections_per_frame)}/{total_frames} frames")
    
    # Associate into tracks
    tracks = {}
    next_track_id = 0
    for frame_idx in sorted(detections_per_frame.keys()):
        frame_detections = detections_per_frame[frame_idx]
        if not frame_detections:
            continue
        
        active_tracks = {}
        lookback = 30
        for tid, track_data in tracks.items():
            last_frame = track_data[-1][0]
            if frame_idx - last_frame <= lookback:
                active_tracks[tid] = track_data[-1][1]  # Last box
        
        if not active_tracks:
            for box, score, label in frame_detections:
                tracks[next_track_id] = [(frame_idx, box, score, label)]
                next_track_id += 1
        else:
            track_ids = list(active_tracks.keys())
            cost_matrix = np.zeros((len(frame_detections), len(track_ids)))
            for i, (det_box, det_score, det_label) in enumerate(frame_detections):
                for j, track_id in enumerate(track_ids):
                    track_box = active_tracks[track_id]
                    iou = compute_iou(det_box, track_box)
                    cost_matrix[i, j] = -iou
            
            det_indices, track_indices = linear_sum_assignment(cost_matrix)
            matched_dets = set()
            for det_idx, track_idx in zip(det_indices, track_indices):
                iou = -cost_matrix[det_idx, track_idx]
                if iou >= iou_thresh:
                    track_id = track_ids[track_idx]
                    box, score, label = frame_detections[det_idx]
                    tracks[track_id].append((frame_idx, box, score, label))
                    matched_dets.add(det_idx)
            
            for i, (box, score, label) in enumerate(frame_detections):
                if i not in matched_dets:
                    tracks[next_track_id] = [(frame_idx, box, score, label)]
                    next_track_id += 1
    
    print(f"✓ Found {len(tracks)} potential bag tracks")
    
    # Fuse tracks with high IOU overlap
    tracks = fuse_overlapping_tracks(tracks, iou_threshold=0.7)
    print(f"✓ After fusion: {len(tracks)} unique tracks")
    
    # Find best detection per track
    best_per_track = {}
    for track_id, track_data in tracks.items():
        if len(track_data) < min_detections:
            continue
        best_idx = max(range(len(track_data)), key=lambda i: track_data[i][2])
        frame_idx, box, score, label = track_data[best_idx]
        best_per_track[track_id] = {
            'frame_idx': frame_idx, 'box': box, 'score': score, 'label': label,
            'class_name': BAG_CLASS_NAMES.get(label, f"Class {label}"),
            'num_detections': len(track_data)
        }
    
    print(f"✓ Selected {len(best_per_track)} tracks with ≥{min_detections} detections")
    print(f"  → Tracking ALL {len(best_per_track)} bags (one representative prompt per track)")
    
    for tid, info in sorted(best_per_track.items(), key=lambda x: x[1]['score'], reverse=True):
        print(f"  Track {tid}: {info['class_name']}, {info['num_detections']} frames, "
              f"best at frame {info['frame_idx']} (conf={info['score']:.3f})")
    
    return best_per_track, all_frames, (img_width, img_height)


def track_single_bag_with_sam3(predictor, frames_dir, best_detection, num_frames, img_dims):
    """Track a single bag with SAM3 using its own inference state."""
    img_width, img_height = img_dims
    frame_idx = best_detection['frame_idx']
    box = best_detection['box']
    x1, y1, x2, y2 = box
    
    # Create inference state for this bag
    inference_state = predictor.init_state(video_path=frames_dir)
    
    # Add prompt
    box_norm = np.array([[x1 / img_width, y1 / img_height, x2 / img_width, y2 / img_height]], dtype=np.float32)
    with torch.amp.autocast('cuda', enabled=torch.cuda.is_available(), dtype=torch.float16):
        _, out_obj_ids, _, _ = predictor.add_new_points_or_box(
            inference_state=inference_state, frame_idx=frame_idx, obj_id=1, box=box_norm
        )
    
    # Propagate forward
    video_segments = {}
    with torch.amp.autocast('cuda', enabled=torch.cuda.is_available(), dtype=torch.float16):
        for response in predictor.propagate_in_video(
            inference_state, start_frame_idx=frame_idx, max_frame_num_to_track=num_frames, 
            reverse=False, propagate_preflight=True
        ):
            f_idx, obj_ids, _, video_res_masks, _ = response
            for i, obj_id in enumerate(obj_ids):
                video_segments[f_idx] = (video_res_masks[i] > 0.0).cpu().numpy().squeeze()
    
    # Propagate backward
    with torch.amp.autocast('cuda', enabled=torch.cuda.is_available(), dtype=torch.float16):
        for response in predictor.propagate_in_video(
            inference_state, start_frame_idx=frame_idx, max_frame_num_to_track=frame_idx + 1, 
            reverse=True, propagate_preflight=False
        ):
            f_idx, obj_ids, _, video_res_masks, _ = response
            for i, obj_id in enumerate(obj_ids):
                video_segments[f_idx] = (video_res_masks[i] > 0.0).cpu().numpy().squeeze()
    
    return video_segments


def main():
    VIDEO_PATH = "/home/veesion/sam3/theft_g20-montenotte_2021-02-05_cam_13_15h19m37s_exploitable_sequence_0_split_0.mp4"
    CONFIG_PATH = "/home/veesion/Bag-detector/D-FINE/configs/dfine/custom/objects365/dfine_hgnetv2_x_obj2custom.yml"
    CHECKPOINT_PATH = "/home/veesion/Bag-detector/D-FINE/dfine_bag_detector.pth"
    OUTPUT_DIR = "/home/veesion/sam3/output_all_tracks"
    DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("="*80)
    print("TRACK ALL BAG TRACKS WITH SAM3 (OPTIMIZED - FP16 + TF32)")
    print("="*80)
    print(f"Video: {VIDEO_PATH}")
    print(f"Device: {DEVICE}")
    print(f"Output: {OUTPUT_DIR}")
    print()
    
    # Enable performance optimizations
    if torch.cuda.is_available():
        print("Enabling CUDA optimizations...")
        # Enable TF32 for faster matmul (PyTorch 2.9+ API)
        torch.backends.cuda.matmul.fp32_precision = 'tf32'
        torch.backends.cudnn.conv.fp32_precision = 'tf32'
        # Enable cuDNN benchmarking for optimal kernels
        torch.backends.cudnn.benchmark = True
        # Enable CUDA graphs (when possible)
        torch._inductor.config.triton.cudagraphs = True
        # Suppress Triton compilation errors for cleaner output
        torch._dynamo.config.suppress_errors = True
        # Use faster Triton config
        torch._inductor.config.coordinate_descent_tuning = True
        torch._inductor.config.triton.unique_kernel_names = True
        print("✓ TF32, cuDNN, CUDA graphs, and Triton optimizations enabled")
        print("✓ Using FP16 mixed precision (native on TITAN RTX)")
    
    # Load detector
    print("\nLoading bag detector...")
    bag_detector = load_bag_detector(CONFIG_PATH, CHECKPOINT_PATH, DEVICE)
    bag_detector.eval()
    
    # Note: Skipping torch.compile for bag detector due to incompatibility with conv_bn_fused layers
    # Mixed precision and TF32 are still active for acceleration
    print("✓ Bag detector loaded (using mixed precision + TF32)\n")
    
    # Detect and track
    best_per_track, all_frames, img_dims = detect_and_track_bags(bag_detector, VIDEO_PATH, DEVICE)
    if not best_per_track:
        print("\n⚠️  No bag tracks found!")
        return
    
    # Initialize SAM3
    print("\nStep 2: Initializing SAM3...")
    sam3_model = build_sam3_video_model(device=DEVICE)
    predictor = sam3_model.tracker
    predictor.backbone = sam3_model.detector.backbone
    
    # Compile SAM3 components (once per process)
    if torch.cuda.is_available():
        print("Compiling SAM3 components with torch.compile (aggressive)...")
        # Use reduce-overhead mode for better performance at cost of compilation time
        compile_opts = {"mode": "reduce-overhead", "fullgraph": False}
        
        # Compile the image encoder (backbone)
        predictor.backbone = torch.compile(predictor.backbone, **compile_opts)
        # Compile the memory encoder
        if hasattr(predictor, 'memory_encoder'):
            predictor.memory_encoder = torch.compile(predictor.memory_encoder, **compile_opts)
        # Compile the memory attention module  
        if hasattr(predictor, 'memory_attention'):
            predictor.memory_attention = torch.compile(predictor.memory_attention, **compile_opts)
        # Compile the mask decoder
        if hasattr(predictor, 'sam_mask_decoder'):
            predictor.sam_mask_decoder = torch.compile(predictor.sam_mask_decoder, **compile_opts)
        print("✓ SAM3 components compiled (reduce-overhead mode)")
    print("✓ SAM3 initialized")
    
    # Save frames
    print("\nStep 3: Preparing frames...")
    frames_dir = os.path.join(OUTPUT_DIR, "frames_temp")
    os.makedirs(frames_dir, exist_ok=True)
    for i, frame_rgb in enumerate(tqdm(all_frames, desc="Saving frames")):
        Image.fromarray(frame_rgb).save(os.path.join(frames_dir, f"{i:05d}.jpg"), quality=95)
    print(f"✓ Saved {len(all_frames)} frames")
    
    # Track each bag separately
    print(f"\nStep 4: Tracking {len(best_per_track)} bags with SAM3...")
    all_track_masks = {}
    for track_id, best_det in tqdm(list(best_per_track.items()), desc="Tracking bags"):
        video_segments = track_single_bag_with_sam3(predictor, frames_dir, best_det, len(all_frames), img_dims)
        all_track_masks[track_id] = {'segments': video_segments, 'info': best_det}
        print(f"  ✓ Track {track_id} ({best_det['class_name']}): {len(video_segments)} frames")
    
    # Create output video
    print("\nStep 5: Creating output video...")
    img_width, img_height = img_dims
    output_video_path = os.path.join(OUTPUT_DIR, "all_bags_tracked.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_video = cv2.VideoWriter(output_video_path, fourcc, 30, (img_width, img_height))
    
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255), 
              (255, 255, 0), (128, 0, 255), (0, 128, 255), (255, 128, 0), (128, 255, 0)]
    
    for frame_idx, frame_rgb in enumerate(tqdm(all_frames, desc="Writing video")):
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        overlay = frame_bgr.copy()
        
        for track_id, track_data in all_track_masks.items():
            segments = track_data['segments']
            info = track_data['info']
            if frame_idx in segments:
                mask = segments[frame_idx]
                if mask.sum() > 0:
                    color = colors[track_id % len(colors)]
                    overlay[mask] = color
                    
                    mask_coords = np.where(mask)
                    if len(mask_coords[0]) > 0:
                        y_min, y_max = mask_coords[0].min(), mask_coords[0].max()
                        x_min, x_max = mask_coords[1].min(), mask_coords[1].max()
                        cv2.rectangle(overlay, (x_min, y_min), (x_max, y_max), color, 2)
                        label = f"{info['class_name']} #{track_id}"
                        cv2.putText(overlay, label, (x_min, y_min-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        frame_output = cv2.addWeighted(frame_bgr, 0.6, overlay, 0.4, 0)
        cv2.putText(frame_output, f"Frame {frame_idx}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        out_video.write(frame_output)
    
    out_video.release()
    
    print()
    print("="*80)
    print("✓ COMPLETE!")
    print("="*80)
    print(f"Tracked {len(best_per_track)} bags")
    print(f"Output video: {output_video_path}")
    for track_id, track_data in all_track_masks.items():
        info = track_data['info']
        print(f"  Track {track_id}: {info['class_name']}, {len(track_data['segments'])} frames")
    print()


if __name__ == "__main__":
    with torch.inference_mode():
        main()

