#!/usr/bin/env python3
"""
Part 1: Pure-Python Action-Preserving 4-Camera Video Augmentation Pipeline
==========================================================================
ZERO ComfyUI JSON workflows. Designed for Google Colab L4 (24 GB) & local testing.

4 Resumable Stages:
  1. extract  — Exact AV1 decoding via PyAV (OpenCV fallback) -> 400 frames/cam @ 50 Hz
  2. segment  — SAM 2.1 Video Predictor (or local heuristic fallback) -> robot,
                screwdriver, cup, and protected bg_table masks + frame-0 preview overlay
  3. augment  — Layer 1: Luminance-preserving CIE-LAB recolor (0.00 px drift) on objects
                Layer 2: Masked tabletop/lighting via Diffusers WanVACEPipeline (`--bg_mode vace`)
                         OR fast shadow-preserving PBR texture swap (`--bg_mode pbr_fast`)
                Layer 3: Hard pixel-lock composite of original robot + recolored objects
  4. verify   — Quantitative Action-Invariance QA Gate (IoU, Canny edge shift, flicker, Delta-E)
                + exports synchronized 640x480 2x2 50 Hz MP4 mosaic & side-by-side preview
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = str(REPO_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

try:
    from physical_ai.paths import resolve_default_augmented_dir, resolve_local_dataset_dir
except Exception:
    def resolve_local_dataset_dir() -> str:
        return os.environ.get("ALOHA_DATASET_DIR", str(REPO_ROOT / "data" / "aloha_static_screw_driver"))

    def resolve_default_augmented_dir() -> str:
        return os.environ.get("ALOHA_AUGMENTED_DIR", str(REPO_ROOT / "augmented_dataset"))

DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "part1_augmentation.json"
DEFAULT_CAMS = ["cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist"]


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def round_to_16(val: int) -> int:
    return max(16, (val // 16) * 16)


def snap_wan_frames(n: int) -> int:
    """Wan VACE requires frame count of form 4*k + 1."""
    if n < 5:
        return 5
    return ((n - 1) // 4) * 4 + 1


def write_video_mp4(frames_bgr: list[np.ndarray], out_path: Path, fps: float = 50.0) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_bgr[0].shape[:2]
    # Prefer PyAV libx264 (clean browser/Colab playback), fall back to OpenCV mp4v.
    try:
        import av

        container = av.open(str(out_path), mode="w")
        stream = container.add_stream("libx264", rate=int(round(fps)))
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "veryfast"}
        for bgr in frames_bgr:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            vf = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(vf):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        container.close()
        return
    except Exception:
        pass

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    for bgr in frames_bgr:
        writer.write(bgr)
    writer.release()


def read_episode_frames_av(video_path: Path, start_frame: int, count: int) -> list[np.ndarray]:
    """Exact sequential AV1/H264 decode using PyAV (avoids OpenCV GOP seek drift)."""
    import av

    frames: list[np.ndarray] = []
    end_frame = start_frame + count
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for idx, frame in enumerate(container.decode(stream)):
            if idx < start_frame:
                continue
            if idx >= end_frame:
                break
            frames.append(frame.to_ndarray(format="bgr24"))
    return frames


def read_episode_frames_cv2(video_path: Path, start_frame: int, count: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames: list[np.ndarray] = []
    for _ in range(count):
        ok, img = cap.read()
        if not ok:
            break
        frames.append(img)
    cap.release()
    return frames


def extract_episode_camera(video_path: Path, out_dir: Path, start_frame: int, count: int, overwrite: bool = False) -> list[Path]:
    existing = sorted(out_dir.glob("*.jpg"))
    if len(existing) == count and not overwrite:
        return existing

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()

    try:
        frames = read_episode_frames_av(video_path, start_frame, count)
        if len(frames) < count:
            raise RuntimeError(f"PyAV decoded {len(frames)}/{count} frames")
    except Exception as exc:
        print(f"  [extract] PyAV fallback ({exc}) -> OpenCV for {video_path.name}")
        frames = read_episode_frames_cv2(video_path, start_frame, count)

    if len(frames) == 0:
        raise RuntimeError(f"Zero frames decoded from {video_path} starting at {start_frame}")

    paths: list[Path] = []
    for i, img in enumerate(frames):
        p = out_dir / f"{i:06d}.jpg"
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        paths.append(p)
    return paths


# ---------------------------------------------------------------------------
# Stage 2: Segmentation (SAM 2.1 Video Predictor + Auto-Heuristic Fallback)
# ---------------------------------------------------------------------------

def detect_auto_masks_heuristic(bgr: np.ndarray, cam_name: str = "") -> dict[str, np.ndarray]:
    """
    Fast classical CV mask estimator calibrated for ALOHA static screwdriver scenes.
    Used for:
      - zero-GPU local smoke tests (`--seg_backend heuristic`)
      - automatic frame-0 prompt seeding for SAM 2.1 when a camera has no manual clicks.
    """
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    b_ch, g_ch, r_ch = bgr[:, :, 0].astype(np.int16), bgr[:, :, 1].astype(np.int16), bgr[:, :, 2].astype(np.int16)

    # 1. Blue cup: strong cyan/blue hue & saturation (excluding pale table glare)
    cup = (hh >= 86) & (hh <= 122) & (ss >= 65) & (vv >= 55)
    cup = cv2.morphologyEx(cup.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cup = cv2.morphologyEx(cup, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)).astype(bool)

    # 2. Yellow/cream screwdriver handle: bright warm/cream blob away from cup & tape border
    warm_cream = (
        (vv >= 180)
        & (r_ch - b_ch >= 8)
        & (g_ch - b_ch >= 8)
        & (~cup)
    )
    yellow_sat = (hh >= 14) & (hh <= 45) & (ss >= 28) & (vv >= 110) & (~cup)
    screw_cand = (warm_cream | yellow_sat).astype(np.uint8)
    screw_cand = cv2.morphologyEx(screw_cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    screw_cand = cv2.morphologyEx(screw_cand, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    # Reject large flat border/wall regions & tiny speckles
    screw = np.zeros((h, w), dtype=bool)
    num_l, labels, stats, centroids = cv2.connectedComponentsWithStats(screw_cand)
    for lbl in range(1, num_l):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        cx, cy = centroids[lbl]
        if area < 80 or area > int(0.08 * h * w):
            continue
        # On overhead view, reject far-edge bright gripper mounts and central straight white strip
        if cam_name == "cam_high":
            if cx < 0.14 * w or cx > 0.86 * w or cy < 0.08 * h:
                continue
            aspect = max(bw, bh) / max(1.0, min(bw, bh))
            if aspect > 7.5:
                continue
        screw |= (labels == lbl)

    # 3. Robot arms / grippers: strong edge-rich dark/white assemblies entering from left/right/bottom
    # In overhead view, protect side margins aggressively so arms stay untouched.
    robot = np.zeros((h, w), dtype=bool)
    if cam_name == "cam_high":
        # Detect bright white 3D-printed gripper tips near edges + attached dark linkages
        white_gripper = (ss < 40) & (vv > 210)
        gray_val = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray_val, 50, 140)
        side_zone = np.zeros((h, w), dtype=bool)
        side_zone[:, : int(0.22 * w)] = True
        side_zone[:, int(0.78 * w) :] = True
        # Grow from white gripper zones & dark structural edge regions in side zone
        seed = (white_gripper | (edges > 0) | (vv < 65)) & side_zone
        robot = cv2.dilate(seed.astype(np.uint8), np.ones((9, 9), np.uint8), iterations=1).astype(bool)
        robot &= (~cup) & (~screw)
        # Keep also any bright white gripper moving inward connected to border edges
        white_in = cv2.morphologyEx(white_gripper.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        num_r, lbl_r, st_r, _ = cv2.connectedComponentsWithStats(white_in)
        for lbl in range(1, num_r):
            x, y, bw, bh, area = st_r[lbl]
            if area > 400 and (x < 0.05 * w or (x + bw) > 0.95 * w):
                comp = (lbl_r == lbl)
                robot |= cv2.dilate(comp.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1).astype(bool)
        robot &= (~cup) & (~screw)
    else:
        # For wrist/low cams, protect dark/high-contrast robot hardware around frame border
        gray_val = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray_val, 60, 160)
        dark_struct = (vv < 55) & (ss < 80)
        white_grip = (vv > 210) & (ss < 35)
        robot = cv2.dilate((dark_struct | white_grip | (edges > 0)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        robot &= (~cup) & (~screw)

    # 4. Protected tabletop/background editable region (dilate exclusion halo to avoid bleed)
    fg = robot | cup | screw
    fg_halo = cv2.dilate(fg.astype(np.uint8), np.ones((11, 11), np.uint8), iterations=1).astype(bool)
    bg_table = ~fg_halo
    return {
        "robot": robot,
        "screwdriver": screw,
        "cup": cup,
        "bg_table": bg_table,
    }


def _seed_points_from_mask(mask: np.ndarray, max_pts: int = 2) -> list[list[float]]:
    h, w = mask.shape[:2]
    num_l, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    comps = []
    for lbl in range(1, num_l):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area >= 80:
            comps.append((area, centroids[lbl][0] / w, centroids[lbl][1] / h))
    comps.sort(reverse=True)
    return [[round(cx, 4), round(cy, 4)] for _, cx, cy in comps[:max_pts]]


def run_sam2_video_segment(
    frame_dir: Path,
    cam_name: str,
    cfg: dict[str, Any],
    sam2_ckpt: Path,
    num_frames: int,
    device: str = "cuda",
) -> dict[str, np.ndarray]:
    """Runs Meta SAM 2.1 Video Predictor across all frames of one camera view."""
    import torch
    from sam2.build_sam import build_sam2_video_predictor

    frame0 = cv2.imread(str(frame_dir / "000000.jpg"))
    h, w = frame0.shape[:2]
    auto_m = detect_auto_masks_heuristic(frame0, cam_name=cam_name)

    prompts = dict(cfg.get("camera_prompts_norm", {}).get(cam_name, {}))
    # Fill any empty prompt lists automatically from frame-0 heuristic detections
    obj_specs = [
        (1, "cup", prompts.get("cup") or _seed_points_from_mask(auto_m["cup"], max_pts=2)),
        (2, "screwdriver", prompts.get("screwdriver") or _seed_points_from_mask(auto_m["screwdriver"], max_pts=2)),
        (3, "robot", prompts.get("robot") or _seed_points_from_mask(auto_m["robot"], max_pts=3)),
    ]

    active_specs = [(oid, name, pts) for oid, name, pts in obj_specs if len(pts) > 0]
    masks_out = {
        "robot": np.zeros((num_frames, h, w), dtype=bool),
        "screwdriver": np.zeros((num_frames, h, w), dtype=bool),
        "cup": np.zeros((num_frames, h, w), dtype=bool),
    }

    if not active_specs:
        print(f"  [SAM2] No seed objects found for {cam_name}; defaulting bg_table=all")
        masks_out["bg_table"] = np.ones((num_frames, h, w), dtype=bool)
        return masks_out

    model_cfg = cfg["sam2"]["model_cfg"]
    predictor = build_sam2_video_predictor(model_cfg, str(sam2_ckpt), device=torch.device(device))
    id_to_name = {oid: name for oid, name, _ in active_specs}

    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    autocast_dtype = torch.bfloat16 if use_bf16 else torch.float16

    with torch.inference_mode(), torch.autocast("cuda" if device.startswith("cuda") else "cpu", dtype=autocast_dtype):
        state = predictor.init_state(video_path=str(frame_dir))
        for oid, name, norm_pts in active_specs:
            px_pts = np.array([[p[0] * w, p[1] * h] for p in norm_pts], dtype=np.float32)
            labels = np.ones(len(px_pts), dtype=np.int32)
            predictor.add_new_points_or_box(state, frame_idx=0, obj_id=oid, points=px_pts, labels=labels)
            print(f"  [SAM2] {cam_name} seeded {name} (id={oid}) with {len(px_pts)} pt(s): {px_pts.astype(int).tolist()}")

        for f_idx, obj_ids, mask_logits in predictor.propagate_in_video(state):
            if f_idx >= num_frames:
                break
            for i, oid in enumerate(obj_ids):
                name = id_to_name.get(int(oid))
                if name is not None:
                    m = (mask_logits[i] > 0.0).squeeze().detach().cpu().numpy().astype(bool)
                    masks_out[name][f_idx] = m

    # Release GPU memory before moving to next camera / VACE stage
    del predictor
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # Build protected editable background mask with safety margin around fg
    bg = np.zeros((num_frames, h, w), dtype=bool)
    kernel = np.ones((11, 11), np.uint8)
    for f_idx in range(num_frames):
        fg = masks_out["robot"][f_idx] | masks_out["screwdriver"][f_idx] | masks_out["cup"][f_idx]
        fg_halo = cv2.dilate(fg.astype(np.uint8), kernel, iterations=1).astype(bool)
        bg[f_idx] = ~fg_halo
    masks_out["bg_table"] = bg
    return masks_out


def load_sam3_video_model(model_id: str, device: str = "cuda"):
    """Loads Meta SAM 3 Video model + processor from Hugging Face (requires gated HF_TOKEN)."""
    import torch
    from transformers import Sam3VideoModel, Sam3VideoProcessor

    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    token = os.environ.get("HF_TOKEN") or None
    try:
        print(f"  [SAM3] Loading {model_id} ({dtype}) on {device}...")
        model = Sam3VideoModel.from_pretrained(model_id, dtype=dtype, token=token).to(device)
        processor = Sam3VideoProcessor.from_pretrained(model_id, token=token)
        model.eval()
        return model, processor, dtype
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load gated model '{model_id}'.\n"
            "  1. Request/accept license at https://huggingface.co/facebook/sam3\n"
            "  2. Set HF_TOKEN in Colab (os.environ['HF_TOKEN']='hf_...' or huggingface_hub.login())\n"
            f"Original error: {exc}"
        ) from exc


def _union_sam3_masks(
    raw_masks: Any,
    target_h: int,
    target_w: int,
    max_area_px: int | None = None,
    scores: Any = None,
    min_score: float = 0.0,
) -> tuple[np.ndarray | None, int]:
    """Converts SAM 3 postprocessed instance masks into a single (H, W) bool mask with area/score filtering."""
    if raw_masks is None:
        return None, 0
    import torch

    if isinstance(raw_masks, torch.Tensor):
        arr = raw_masks.detach().float().cpu().numpy()
    elif isinstance(raw_masks, (list, tuple)):
        if len(raw_masks) == 0:
            return None, 0
        parts = []
        for item in raw_masks:
            if isinstance(item, torch.Tensor):
                parts.append(item.detach().float().cpu().numpy())
            else:
                parts.append(np.asarray(item, dtype=np.float32))
        arr = np.stack(parts, axis=0)
    else:
        arr = np.asarray(raw_masks, dtype=np.float32)

    if arr.size == 0:
        return None, 0
    if arr.ndim == 4:
        arr = arr.reshape(-1, arr.shape[-2], arr.shape[-1])
    elif arr.ndim == 2:
        arr = arr[None, :, :]

    score_arr = None
    if scores is not None:
        if isinstance(scores, torch.Tensor):
            score_arr = scores.detach().float().cpu().numpy().reshape(-1)
        else:
            score_arr = np.asarray(scores, dtype=np.float32).reshape(-1)

    kept = []
    rejected = 0
    for i in range(arr.shape[0]):
        if score_arr is not None and i < len(score_arr) and score_arr[i] < min_score:
            rejected += 1
            continue
        inst = arr[i] > 0.5
        if inst.shape != (target_h, target_w):
            inst = cv2.resize(inst.astype(np.uint8), (target_w, target_h), interpolation=cv2.INTER_NEAREST) > 0
        if max_area_px is not None and int(inst.sum()) > max_area_px:
            rejected += 1
            continue
        if np.any(inst):
            kept.append(inst)

    if not kept:
        return None, rejected
    union = np.logical_or.reduce(kept).astype(bool)
    return union, rejected


def run_sam3_video_segment(
    model: Any,
    processor: Any,
    dtype: Any,
    frame_paths: list[Path],
    cam_name: str,
    cfg: dict[str, Any],
    device: str = "cuda",
    target_groups: tuple[str, ...] = ("cup", "screwdriver"),
    base_masks: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Runs Meta SAM 3 text-prompted concept segmentation & tracking across all frames."""
    import torch

    frames_bgr = [cv2.imread(str(p)) for p in frame_paths]
    num_frames = len(frames_bgr)
    h, w = frames_bgr[0].shape[:2]

    rotate_cw90 = cam_name in set(cfg.get("sam3", {}).get("rotate_cw90_cams", []))
    if rotate_cw90:
        video_rgb = [cv2.cvtColor(cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE), cv2.COLOR_BGR2RGB) for im in frames_bgr]
    else:
        video_rgb = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in frames_bgr]

    concept_prompts: dict[str, list[str]] = cfg["sam3"]["concept_prompts"]
    area_cfg = cfg.get("sam3", {}).get("max_instance_area_frac", {})
    cam_area_fracs = area_cfg.get(cam_name, area_cfg.get("default", {}))

    if base_masks is not None:
        masks_out = {k: base_masks[k].copy() for k in ("robot", "screwdriver", "cup")}
        for g in target_groups:
            masks_out[g] = np.zeros((num_frames, h, w), dtype=bool)
    else:
        masks_out = {
            "robot": np.zeros((num_frames, h, w), dtype=bool),
            "screwdriver": np.zeros((num_frames, h, w), dtype=bool),
            "cup": np.zeros((num_frames, h, w), dtype=bool),
        }

    for group_name in target_groups:
        prompts = concept_prompts.get(group_name, [])
        max_frac = float(cam_area_fracs.get(group_name, 0.5))
        max_area_px = int(max_frac * h * w)
        for text_prompt in prompts:
            t0 = time.perf_counter()
            print(f"    [SAM3] {cam_name} | concept='{text_prompt}' -> {group_name} (max_area={max_area_px}px, {num_frames} frames)")
            with torch.inference_mode():
                session = processor.init_video_session(
                    video=video_rgb,
                    inference_device=device,
                    processing_device="cpu",
                    video_storage_device="cpu",
                    dtype=dtype,
                )
                session = processor.add_text_prompt(inference_session=session, text=text_prompt)
                hits = 0
                total_rejected = 0
                for model_outputs in model.propagate_in_video_iterator(
                    inference_session=session,
                    max_frame_num_to_track=num_frames,
                ):
                    f_idx = int(model_outputs.frame_idx)
                    if f_idx >= num_frames:
                        continue
                    processed = processor.postprocess_outputs(session, model_outputs)
                    raw_m = processed.get("masks") if isinstance(processed, dict) else getattr(processed, "masks", None)
                    raw_s = processed.get("scores") if isinstance(processed, dict) else getattr(processed, "scores", None)
                    uh, uw = (w, h) if rotate_cw90 else (h, w)
                    m_bool, rej = _union_sam3_masks(raw_m, uh, uw, max_area_px=max_area_px, scores=raw_s)
                    total_rejected += rej
                    if m_bool is not None:
                        if rotate_cw90:
                            m_bool = cv2.rotate(m_bool.astype(np.uint8), cv2.ROTATE_90_COUNTERCLOCKWISE) > 0
                        if np.any(m_bool):
                            masks_out[group_name][f_idx] |= m_bool
                            hits += 1
            print(f"      -> detected on {hits}/{num_frames} frames (rejected_blobs={total_rejected}) in {time.perf_counter() - t0:.1f}s")
            del session
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

    # Keep robot intact; only exclude cup overlap from screwdriver & screwdriver/cup from bg_table
    masks_out["screwdriver"] &= ~masks_out["cup"]

    # Clean tiny edge slivers (< 40 px) per frame for cup/screwdriver
    for g in target_groups:
        if g not in ("cup", "screwdriver"):
            continue
        for f_idx in range(num_frames):
            m = masks_out[g][f_idx]
            if not np.any(m):
                continue
            num_l, lbl, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
            clean = np.zeros_like(m)
            for li in range(1, num_l):
                if int(st[li, cv2.CC_STAT_AREA]) >= 40:
                    clean |= (lbl == li)
            masks_out[g][f_idx] = clean

    # Log mask area stability QA immediately
    for g in ("cup", "screwdriver", "robot"):
        areas = masks_out[g].sum(axis=(1, 2))
        if areas.max() > 0:
            print(f"    [MASK QA] {cam_name} {g:11s} | f0={int(areas[0]):5d} | med={int(np.median(areas)):5d} | max={int(areas.max()):5d} (at f{int(areas.argmax())})")

    bg = np.zeros((num_frames, h, w), dtype=bool)
    kernel = np.ones((11, 11), np.uint8)
    for f_idx in range(num_frames):
        fg = masks_out["robot"][f_idx] | masks_out["screwdriver"][f_idx] | masks_out["cup"][f_idx]
        fg_halo = cv2.dilate(fg.astype(np.uint8), kernel, iterations=1).astype(bool)
        bg[f_idx] = ~fg_halo
    masks_out["bg_table"] = bg
    return masks_out


def run_heuristic_video_segment(frame_paths: list[Path], cam_name: str) -> dict[str, np.ndarray]:
    frame0 = cv2.imread(str(frame_paths[0]))
    h, w = frame0.shape[:2]
    n = len(frame_paths)
    masks = {
        "robot": np.zeros((n, h, w), dtype=bool),
        "screwdriver": np.zeros((n, h, w), dtype=bool),
        "cup": np.zeros((n, h, w), dtype=bool),
        "bg_table": np.zeros((n, h, w), dtype=bool),
    }
    for i, fp in enumerate(frame_paths):
        m = detect_auto_masks_heuristic(cv2.imread(str(fp)), cam_name=cam_name)
        for k in masks:
            masks[k][i] = m[k]
    return masks


def save_mask_overlay(frame_bgr: np.ndarray, masks_t: dict[str, np.ndarray], out_path: Path, title: str = "") -> None:
    vis = frame_bgr.astype(np.float32).copy()
    # Blue = robot, Red = screwdriver, Green = cup, subtle yellow tint = untouched bg halo
    overlays = [
        (masks_t["robot"], np.array([255, 110, 40], np.float32), 0.42),
        (masks_t["screwdriver"], np.array([40, 40, 255], np.float32), 0.55),
        (masks_t["cup"], np.array([40, 230, 80], np.float32), 0.45),
    ]
    for m, color, alpha in overlays:
        vis[m] = vis[m] * (1.0 - alpha) + color * alpha
    out = np.clip(vis, 0, 255).astype(np.uint8)
    if title:
        cv2.putText(out, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out)


# ---------------------------------------------------------------------------
# Stage 3A: Deterministic Sub-Pixel CIE-LAB Object Recoloring (0.00 px drift)
# ---------------------------------------------------------------------------

def recolor_lab_masked(bgr: np.ndarray, mask: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
    """
    Luminance-preserving CIE-LAB recoloring inside `mask`.
    Preserves specular highlights, shadows, and exact sub-pixel edges (0.00 px shift).
    """
    if not np.any(mask) or not spec:
        return bgr
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Soft 2 px feather inside mask boundary to eliminate harsh aliasing
    soft = cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 0.8)
    soft = np.clip(soft * spec.get("strength", 1.0), 0.0, 1.0)
    # OpenCV LAB: L in [0..255], a,b in [0..255] centered at 128
    l_scale = float(spec.get("l_scale", 1.0))
    a_dst = 128.0 + float(spec.get("a_target", 0.0))
    b_dst = 128.0 + float(spec.get("b_target", 0.0))

    lab[:, :, 0] = lab[:, :, 0] * (1.0 - soft) + np.clip(lab[:, :, 0] * l_scale, 0.0, 255.0) * soft
    # Modulate target chroma subtly by local luminance so highlights stay realistic
    l_norm = np.clip(lab[:, :, 0] / 215.0, 0.45, 1.10)
    # Roll off chroma on pure specular glare (L > 240)
    glare_damp = np.clip((252.0 - lab[:, :, 0]) / 24.0, 0.25, 1.0)
    eff_a = 128.0 + (a_dst - 128.0) * l_norm * glare_damp
    eff_b = 128.0 + (b_dst - 128.0) * l_norm * glare_damp

    lab[:, :, 1] = lab[:, :, 1] * (1.0 - soft) + np.clip(eff_a, 0.0, 255.0) * soft
    lab[:, :, 2] = lab[:, :, 2] * (1.0 - soft) + np.clip(eff_b, 0.0, 255.0) * soft
    return cv2.cvtColor(np.clip(lab, 0.0, 255.0).astype(np.uint8), cv2.COLOR_LAB2BGR)


def apply_studio_lighting(bgr: np.ndarray, lighting: dict[str, Any]) -> np.ndarray:
    gamma = float(lighting.get("gamma", 1.0))
    temp = float(lighting.get("temp_shift", 0.0))
    if gamma == 1.0 and temp == 0.0:
        return bgr
    f = bgr.astype(np.float32)
    if gamma != 1.0:
        f = 255.0 * np.power(np.clip(f / 255.0, 0.0, 1.0), 1.0 / gamma)
    if temp > 0:
        f[:, :, 2] += temp * 1.2
        f[:, :, 0] -= temp * 0.8
    elif temp < 0:
        f[:, :, 0] -= temp * 1.2
        f[:, :, 2] += temp * 0.8
    return np.clip(f, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Stage 3B: Tabletop Material Generators (`pbr_fast` & `WanVACEPipeline`)
# ---------------------------------------------------------------------------

def make_procedural_tabletop(style: str, h: int, w: int, seed: int = 42) -> np.ndarray:
    """Generates a deterministic, flicker-free PBR tabletop texture (wood/granite/walnut/slate/concrete)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    if style in ("wood", "walnut"):
        # Multi-frequency grain lines + slight knot wave
        warp = 10.0 * np.sin(xx / 62.0) + 4.0 * np.sin(yy / 48.0 + xx / 110.0)
        grain = 0.5 + 0.5 * np.sin((yy + warp) * 0.34)
        fine = 0.5 + 0.5 * np.sin((yy + warp * 0.4) * 1.35)
        n = cv2.GaussianBlur(rng.normal(0.0, 1.0, (h, w)).astype(np.float32), (1, 15), 2.5)
        tex = np.clip(0.55 * grain + 0.30 * fine + 0.15 * (0.5 + 0.25 * n), 0.0, 1.0)
        if style == "wood":
            base_low = np.array([72, 118, 168], np.float32)   # BGR oak dark
            base_hi = np.array([124, 178, 224], np.float32)   # BGR oak light
        else:
            base_low = np.array([34, 52, 86], np.float32)     # BGR walnut dark
            base_hi = np.array([66, 98, 146], np.float32)     # BGR walnut light
        out = base_low[None, None, :] * (1.0 - tex[:, :, None]) + base_hi[None, None, :] * tex[:, :, None]
        return np.clip(out, 0, 255).astype(np.uint8)

    if style == "granite":
        low = cv2.GaussianBlur(rng.uniform(0.0, 1.0, (h, w)).astype(np.float32), (9, 9), 2.0)
        speck = rng.uniform(0.0, 1.0, (h, w)).astype(np.float32)
        dark_fleck = (speck < 0.12).astype(np.float32)
        light_fleck = (speck > 0.90).astype(np.float32)
        g = np.clip(110.0 + 48.0 * low - 55.0 * dark_fleck + 55.0 * light_fleck, 40, 225)
        return np.stack([g * 1.02, g, g * 0.98], axis=-1).astype(np.uint8)

    if style == "slate":
        n1 = cv2.GaussianBlur(rng.normal(0.0, 1.0, (h, w)).astype(np.float32), (17, 17), 4.0)
        n2 = cv2.GaussianBlur(rng.normal(0.0, 1.0, (h, w)).astype(np.float32), (5, 5), 1.2)
        v = np.clip(88.0 + 18.0 * n1 + 9.0 * n2, 48, 150)
        return np.stack([v * 1.12, v * 1.01, v * 0.92], axis=-1).astype(np.uint8)

    # Default: brushed concrete
    n1 = cv2.GaussianBlur(rng.normal(0.0, 1.0, (h, w)).astype(np.float32), (21, 5), 3.0)
    n2 = cv2.GaussianBlur(rng.normal(0.0, 1.0, (h, w)).astype(np.float32), (5, 5), 1.0)
    v = np.clip(142.0 + 22.0 * n1 + 8.0 * n2, 85, 210)
    return np.stack([v, v * 1.01, v * 1.02], axis=-1).astype(np.uint8)


def blend_pbr_tabletop(orig_bgr: np.ndarray, bg_mask: np.ndarray, texture_bgr: np.ndarray) -> np.ndarray:
    """
    Replaces `bg_mask` pixels with `texture_bgr` modulated by the original scene's
    low-frequency illumination ratio so real robot cast shadows remain intact.
    """
    gray = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    illum = cv2.GaussianBlur(gray, (31, 31), 9.0)
    bg_vals = illum[bg_mask] if np.any(bg_mask) else illum
    ref_med = max(25.0, float(np.median(bg_vals)))
    shade = np.clip(illum / ref_med, 0.45, 1.38)[:, :, None]

    retextured = np.clip(texture_bgr.astype(np.float32) * shade, 0.0, 255.0)
    soft_bg = cv2.GaussianBlur(bg_mask.astype(np.float32), (7, 7), 1.8)[:, :, None]
    out = orig_bgr.astype(np.float32) * (1.0 - soft_bg) + retextured * soft_bg
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def load_wan_vace_pipeline(model_id: str, seq_offload: bool = False):
    """Loads Diffusers WanVACEPipeline configured cleanly for 24 GB L4 VRAM."""
    import torch
    from diffusers import AutoencoderKLWan, WanVACEPipeline
    from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

    print(f"  [VACE] Loading model: {model_id}")
    vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanVACEPipeline.from_pretrained(model_id, vae=vae, torch_dtype=torch.bfloat16)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0)

    if seq_offload:
        print("  [VACE] Enabling sequential CPU offload (minimum peak VRAM)...")
        pipe.enable_sequential_cpu_offload()
    else:
        print("  [VACE] Enabling model CPU offload (balanced speed/VRAM for L4 24GB)...")
        pipe.enable_model_cpu_offload()
    return pipe


def run_vace_masked_bg(
    pipe: Any,
    frames_bgr: list[np.ndarray],
    bg_masks: np.ndarray,
    prompt: str,
    negative_prompt: str,
    chunk_frames: int = 49,
    num_steps: int = 20,
    guidance_scale: float = 5.0,
    conditioning_scale: float = 1.0,
    ref_image_bgr: np.ndarray | None = None,
    seed: int = 42,
    stride: int = 1,
) -> list[np.ndarray]:
    """
    Runs pure-Python WanVACEPipeline strictly inside `bg_masks` (white=255 edit, black=0 keep).
    Processes at subsampled `stride` if requested (e.g. stride=5 -> 81 frames from 400 @ 50Hz),
    then holds/blends generated background back to full 400 frames for fast L4 execution.
    """
    import torch

    total_n = len(frames_bgr)
    orig_h, orig_w = frames_bgr[0].shape[:2]
    work_w, work_h = round_to_16(orig_w), round_to_16(orig_h)

    sub_indices = list(range(0, total_n, stride))
    if sub_indices[-1] != total_n - 1:
        sub_indices.append(total_n - 1)

    chunk_sz = snap_wan_frames(chunk_frames)
    gen_sub: list[np.ndarray] = [None] * len(sub_indices)  # type: ignore[list-item]
    ref_pil = None
    if ref_image_bgr is not None:
        ref_pil = Image.fromarray(cv2.cvtColor(cv2.resize(ref_image_bgr, (work_w, work_h)), cv2.COLOR_BGR2RGB))

    pos = 0
    while pos < len(sub_indices):
        end = min(len(sub_indices), pos + chunk_sz)
        cur_idxs = sub_indices[pos:end]
        pad_needed = 0
        raw_len = len(cur_idxs)
        target_len = snap_wan_frames(raw_len)
        if target_len < raw_len:
            target_len = snap_wan_frames(raw_len + 4)
        pad_needed = target_len - raw_len

        vid_pils: list[Image.Image] = []
        mask_pils: list[Image.Image] = []
        # CRITICAL for WanVACE inpainting: fill editable mask==255 pixels with
        # neutral mid-gray (128, 128, 128) so VACE synthesizes the new tabletop
        # instead of copying back the original black table pixels.
        for idx in cur_idxs:
            rgb = cv2.cvtColor(cv2.resize(frames_bgr[idx], (work_w, work_h)), cv2.COLOR_BGR2RGB)
            m_u8 = cv2.resize(bg_masks[idx].astype(np.uint8) * 255, (work_w, work_h), interpolation=cv2.INTER_NEAREST)
            rgb[m_u8 > 127] = (128, 128, 128)
            vid_pils.append(Image.fromarray(rgb))
            mask_pils.append(Image.fromarray(m_u8, mode="L"))
        for _ in range(pad_needed):
            vid_pils.append(vid_pils[-1])
            mask_pils.append(mask_pils[-1])

        # Anchor subsequent chunks seamlessly with previous generated first frame inside mask
        kwargs: dict[str, Any] = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "video": vid_pils,
            "mask": mask_pils,
            "conditioning_scale": conditioning_scale,
            "height": work_h,
            "width": work_w,
            "num_frames": len(vid_pils),
            "num_inference_steps": num_steps,
            "guidance_scale": guidance_scale,
            "generator": torch.Generator(device="cpu").manual_seed(seed + pos),
        }
        if ref_pil is not None:
            kwargs["reference_images"] = [ref_pil]

        out_frames = pipe(**kwargs).frames[0]
        for local_i in range(raw_len):
            arr = np.asarray(out_frames[local_i])
            if arr.dtype != np.uint8:
                arr = np.clip(arr * 255.0 if arr.max() <= 1.5 else arr, 0, 255).astype(np.uint8)
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            if (bgr.shape[1], bgr.shape[0]) != (orig_w, orig_h):
                bgr = cv2.resize(bgr, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            gen_sub[pos + local_i] = bgr

        if pos == 0 and ref_pil is None:
            # Lock subsequent chunks to chunk-0's first generated tabletop appearance
            ref_pil = Image.fromarray(cv2.cvtColor(cv2.resize(gen_sub[0], (work_w, work_h)), cv2.COLOR_BGR2RGB))

        pos += max(1, chunk_sz - 1) if end < len(sub_indices) else chunk_sz

    if stride == 1:
        return gen_sub

    # Linearly interpolate background between generated keyframe indices back to 400 full-rate frames
    full_bg: list[np.ndarray] = []
    ptr = 0
    for f_idx in range(total_n):
        while ptr + 1 < len(sub_indices) and sub_indices[ptr + 1] <= f_idx:
            ptr += 1
        i0 = sub_indices[ptr]
        if ptr + 1 >= len(sub_indices) or f_idx == i0:
            full_bg.append(gen_sub[ptr])
        else:
            i1 = sub_indices[ptr + 1]
            alpha = (f_idx - i0) / float(i1 - i0)
            blended = cv2.addWeighted(gen_sub[ptr], 1.0 - alpha, gen_sub[ptr + 1], alpha, 0.0)
            full_bg.append(blended)
    return full_bg


def build_tabletop_only_bg_mask(
    orig_frames: list[np.ndarray],
    masks_c: dict[str, np.ndarray],
    cam_name: str = "cam_high",
) -> np.ndarray:
    """
    Builds a strict editable matte-tabletop-only mask (`True` = editable tabletop, `False` = keep original).
    Combines:
      1. Temporal-median background differencing (catches BOTH moving robot arms + moved screwdriver!)
      2. Cached SAM 3 cup & robot masks
      3. Frame-0 screwdriver + yellow/cream handle + bright white gripper protection
      4. Uniform dark/neutral tabletop consistency so outer frame rails stay untouched.
    """
    n = len(orig_frames)
    h, w = orig_frames[0].shape[:2]

    # Sample up to 25 evenly spaced frames for clean median background reference
    idxs = np.linspace(0, n - 1, min(25, n), dtype=int)
    stack = np.stack([orig_frames[int(i)] for i in idxs], axis=0)
    bg_med = np.median(stack, axis=0).astype(np.float32)

    # Static frame-0 clean screwdriver mask (avoid any leaked mid-episode SAM 3 arm blobs)
    screw_f0 = masks_c["screwdriver"][0] if int(masks_c["screwdriver"][0].sum()) < int(0.015 * h * w) else np.zeros((h, w), dtype=bool)
    k_close = np.ones((5, 5), np.uint8)
    k_halo = np.ones((5, 5), np.uint8)

    # Protect outer aluminum extrusion rails in fixed overhead view
    border_protect = np.zeros((h, w), dtype=bool)
    if cam_name == "cam_high":
        border_protect[:, : int(0.025 * w)] = True
        border_protect[:, int(0.975 * w) :] = True
        border_protect[: int(0.03 * h), :] = True

    bg_table = np.zeros((n, h, w), dtype=bool)
    for i in range(n):
        img = orig_frames[i]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        b_ch = img[:, :, 0].astype(np.int16)
        g_ch = img[:, :, 1].astype(np.int16)
        r_ch = img[:, :, 2].astype(np.int16)

        # 1. Moving objects & arms relative to temporal median tabletop
        diff = np.max(np.abs(img.astype(np.float32) - bg_med), axis=2)
        moving_fg = diff > 28.0

        # Ignore dark cast shadow zone around the cup so VACE doesn't turn it into a black pad
        cup_shadow_zone = cv2.dilate(masks_c["cup"][i].astype(np.uint8), np.ones((55, 55), np.uint8), iterations=1) > 0
        cup_shadow_only = cup_shadow_zone & (~masks_c["cup"][i]) & (vv < 130) & (ss < 65)
        moving_fg &= ~cup_shadow_only

        # 2. Bright white 3D-printed grippers + dark rubber tips (restrict overhead to arm bands)
        if cam_name == "cam_high":
            arm_band = np.zeros((h, w), dtype=bool)
            arm_band[int(0.18 * h) : int(0.58 * h), : int(0.22 * w)] = True
            arm_band[int(0.18 * h) : int(0.58 * h), int(0.78 * w) :] = True
            white_gripper = ((ss < 45) & (vv > 190)) & arm_band
            dark_gripper = ((ss < 50) & (vv < 120) & (diff > 10.0)) & arm_band
        else:
            white_gripper = (ss < 45) & (vv > 195)
            dark_gripper = np.zeros((h, w), dtype=bool)
        yellow_tool = (hh >= 14) & (hh <= 46) & (ss >= 24) & (vv >= 100) & (r_ch > b_ch + 8)
        blue_cup = masks_c["cup"][i] | ((hh >= 86) & (hh <= 122) & (ss >= 65) & (vv >= 55))

        # 3. Also keep static home-pose arms entering from left/right edges on cam_high
        edge_arms = np.zeros((h, w), dtype=bool)
        if cam_name == "cam_high":
            side = np.zeros((h, w), dtype=bool)
            side[int(0.14 * h) : int(0.65 * h), : int(0.16 * w)] = True
            side[int(0.14 * h) : int(0.65 * h), int(0.84 * w) :] = True
            edge_arms = side & ((vv < 65) | white_gripper | dark_gripper)

        # 4. Keep frame-0 screwdriver if barely moved (diff against f0 is small)
        if np.any(screw_f0):
            f0_diff = np.mean(np.abs(img.astype(np.float32) - orig_frames[0].astype(np.float32)), axis=2)
            static_screw = screw_f0 & (f0_diff < 20.0)
        else:
            static_screw = np.zeros((h, w), dtype=bool)

        protect = moving_fg | masks_c["robot"][i] | blue_cup | yellow_tool | static_screw | white_gripper | dark_gripper | edge_arms | border_protect
        # Clean isolated speckle noise, then add protective halo so diffusion never bleeds onto robot/tools
        protect_u8 = cv2.morphologyEx(protect.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        protect_u8 = cv2.morphologyEx(protect_u8, cv2.MORPH_CLOSE, k_close)
        protect_halo = cv2.dilate(protect_u8, k_halo, iterations=1) > 0
        bg_table[i] = ~protect_halo
    return bg_table


def save_tabletop_mask_preview(orig_bgr: np.ndarray, bg_mask: np.ndarray, out_path: Path, title: str = "") -> None:
    """Green overlay = editable tabletop sent to WanVACE; natural pixels = strictly frozen."""
    vis = orig_bgr.astype(np.float32).copy()
    vis[bg_mask] = vis[bg_mask] * 0.55 + np.array([40, 210, 80], np.float32) * 0.45
    out = np.clip(vis, 0, 255).astype(np.uint8)
    if title:
        cv2.putText(out, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out)


def hard_composite_fg(
    bg_bgr: np.ndarray,
    orig_bgr: np.ndarray,
    fg_protect_mask: np.ndarray,
    screw_mask: np.ndarray,
    cup_mask: np.ndarray,
    profile: dict[str, Any],
    object_recolor: bool = True,
) -> np.ndarray:
    """
    Re-applies protected original pixels strictly on top of the augmented tabletop
    so robot arms, blue cup, and yellow screwdriver stay 100.00% locked to actions.
    """
    fg_src = orig_bgr.copy()
    if object_recolor:
        fg_src = recolor_lab_masked(fg_src, screw_mask, profile.get("screwdriver_lab", {}))
        fg_src = recolor_lab_masked(fg_src, cup_mask, profile.get("cup_lab", {}))

    soft_fg = cv2.GaussianBlur(fg_protect_mask.astype(np.float32), (5, 5), 1.1)[:, :, None]
    out = bg_bgr.astype(np.float32) * (1.0 - soft_fg) + fg_src.astype(np.float32) * soft_fg
    out = np.clip(out, 0.0, 255.0).astype(np.uint8)
    if object_recolor:
        return apply_studio_lighting(out, profile.get("lighting", {}))
    return out


# ---------------------------------------------------------------------------
# Stage 4: Action-Invariance QA Gate
# ---------------------------------------------------------------------------

def evaluate_action_invariance(
    orig_frames: list[np.ndarray],
    aug_frames: list[np.ndarray],
    masks: dict[str, np.ndarray],
    sample_step: int = 5,
) -> dict[str, float]:
    """
    Computes objective pixel-lock metrics on robot + manipulated objects:
      - fg_edge_iou: Canny edge IoU inside robot+object region (1.00 = exact geometry lock)
      - median_edge_shift_px: Chamfer distance shift between orig & aug edges inside fg
      - recolor_delta_e: Mean CIE-LAB Delta-E color shift inside screwdriver mask
      - flicker_ratio: aug temporal L1 diff / orig temporal L1 diff (1.0 = no added flicker)
    """
    edge_ious: list[float] = []
    edge_shifts: list[float] = []
    delta_es: list[float] = []
    orig_diffs: list[float] = []
    aug_diffs: list[float] = []

    n = min(len(orig_frames), len(aug_frames))
    prev_o = None
    prev_a = None

    for idx in range(0, n, max(1, sample_step)):
        o = orig_frames[idx]
        a = aug_frames[idx]
        fg = masks["robot"][idx] | masks["screwdriver"][idx] | masks["cup"][idx]
        if np.any(fg):
            eo = (cv2.Canny(cv2.cvtColor(o, cv2.COLOR_BGR2GRAY), 60, 150) > 0) & fg
            ea = (cv2.Canny(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), 60, 150) > 0) & fg
            # 1-px dilated edge IoU tolerates lighting gamma tweaks without hiding geometric shifts
            eo_d = cv2.dilate(eo.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            ea_d = cv2.dilate(ea.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            inter = int((eo & ea_d).sum())
            union = int((eo | ea).sum())
            if union > 10 and np.any(eo) and np.any(ea):
                edge_ious.append(inter / float(union))
                dt = cv2.distanceTransform((~eo).astype(np.uint8), cv2.DIST_L2, 3)
                edge_shifts.append(float(np.median(dt[ea])))

        sm = masks["screwdriver"][idx]
        if int(sm.sum()) > 30:
            lo = cv2.cvtColor(o, cv2.COLOR_BGR2LAB).astype(np.float32)
            la = cv2.cvtColor(a, cv2.COLOR_BGR2LAB).astype(np.float32)
            de = np.linalg.norm(la[sm] - lo[sm], axis=1)
            delta_es.append(float(np.mean(de)))

        if prev_o is not None and prev_a is not None:
            orig_diffs.append(float(np.mean(np.abs(o.astype(np.float32) - prev_o.astype(np.float32)))))
            aug_diffs.append(float(np.mean(np.abs(a.astype(np.float32) - prev_a.astype(np.float32)))))
        prev_o, prev_a = o, a

    mean_o = float(np.mean(orig_diffs)) if orig_diffs else 1.0
    mean_a = float(np.mean(aug_diffs)) if aug_diffs else 1.0
    return {
        "fg_edge_iou": round(float(np.mean(edge_ious)) if edge_ious else 1.0, 4),
        "median_edge_shift_px": round(float(np.median(edge_shifts)) if edge_shifts else 0.0, 3),
        "screwdriver_delta_e": round(float(np.mean(delta_es)) if delta_es else 0.0, 2),
        "flicker_ratio": round(mean_a / max(0.5, mean_o), 3),
    }


# ---------------------------------------------------------------------------
# Main CLI Orchestration
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Part 1 Action-Preserving Video Augmentation (Pure Python)")
    p.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--dataset_dir", type=str, default=resolve_local_dataset_dir())
    p.add_argument("--output_dir", type=str, default=resolve_default_augmented_dir())
    p.add_argument("--episodes", type=int, nargs="+", default=[0])
    p.add_argument("--profile", type=str, default="wood_red", help="Profile name from config or 'rotate' across all 5")
    p.add_argument("--views", type=str, nargs="+", default=DEFAULT_CAMS, help="Subset of cameras to segment/augment/verify (e.g. --views cam_high)")
    p.add_argument("--stage", type=str, nargs="+", default=["all"], choices=["extract", "segment", "augment", "verify", "all"])
    p.add_argument("--seg_backend", choices=["sam3", "sam2", "heuristic"], default="sam3")
    p.add_argument("--target_groups", type=str, nargs="+", default=None, choices=["cup", "screwdriver", "robot"],
                   help="SAM 3 object groups to track (defaults to 'cup screwdriver' for keep_orig, all 3 otherwise)")
    p.add_argument("--sam3_model", type=str, default=None, help="Override SAM 3 HF model ID (default: facebook/sam3)")
    p.add_argument("--sam2_ckpt", type=str, default="/content/checkpoints/sam2.1_hiera_small.pt")
    p.add_argument("--bg_mode", choices=["keep_orig", "pbr_fast", "vace"], default="keep_orig")
    p.add_argument("--bg_mask_mode", choices=["sam3", "tabletop_protect"], default="tabletop_protect",
                   help="Mask source for tabletop replacement (tabletop_protect protects arms/cup/screwdriver via median+SAM3)")
    p.add_argument("--object_recolor", choices=["lab", "none"], default="lab",
                   help="Set 'none' to change ONLY the tabletop while keeping cup, screwdriver, and arms 100%% original")
    p.add_argument("--vace_model", choices=["1.3b", "14b", "wan22_fun_14b"], default="1.3b")
    p.add_argument("--vace_steps", type=int, default=20)
    p.add_argument("--vace_guidance", type=float, default=6.0)
    p.add_argument("--vace_chunk_frames", type=int, default=49)
    p.add_argument("--vace_stride", type=int, default=5, help="Frame stride for VACE (5 -> 81 keyframes from 400 @ 50Hz)")
    p.add_argument("--seq_offload", action="store_true", help="Use sequential CPU offload for tightest VRAM")
    p.add_argument("--max_frames", type=int, default=400, help="Frames per episode (default 400 = full 8.0s @ 50Hz)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--merge_masks", action="store_true", help="Re-run only --target_groups and keep other cached masks in masks.npz")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    all_cams: list[str] = cfg["dataset"]["cams"]
    fps = float(cfg["dataset"]["fps"])
    ep_len = int(cfg["dataset"]["frames_per_episode"])
    n_frames = min(int(args.max_frames), ep_len)
    tile_w = int(cfg["dataset"]["mosaic_tile_width"])
    tile_h = int(cfg["dataset"]["mosaic_tile_height"])
    profiles_by_name = {p["name"]: p for p in cfg["profiles"]}
    all_profiles = cfg["profiles"]

    active_cams = [c for c in all_cams if c in args.views]
    if not active_cams:
        raise ValueError(f"--views {args.views} did not match any known camera in {all_cams}")
    target_groups = tuple(args.target_groups) if args.target_groups else (
        ("cup", "screwdriver") if args.bg_mode == "keep_orig" else ("cup", "screwdriver", "robot")
    )

    stages = {"extract", "segment", "augment", "verify"} if "all" in args.stage else set(args.stage)
    out_root = Path(args.output_dir) / "part1_vace"
    out_root.mkdir(parents=True, exist_ok=True)

    vace_pipe = None
    if "augment" in stages and args.bg_mode == "vace":
        model_id = cfg["vace_models"][args.vace_model]
        vace_pipe = load_wan_vace_pipeline(model_id, seq_offload=args.seq_offload)

    qa_summary: list[dict[str, Any]] = []

    for idx_ep, ep_id in enumerate(args.episodes):
        t_ep = time.perf_counter()
        profile = all_profiles[idx_ep % len(all_profiles)] if args.profile == "rotate" else profiles_by_name[args.profile]
        ep_dir = out_root / f"ep_{ep_id:03d}"
        start_frame = ep_id * ep_len
        print(f"\n=== Episode {ep_id:03d} | Profile: {profile['name']} | Mode: {args.bg_mode} | Views: {active_cams} | Targets: {list(target_groups)} | Frames: {n_frames} ===")

        # 1. EXTRACT
        cam_frame_paths: dict[str, list[Path]] = {}
        for cam in active_cams:
            fdir = ep_dir / "frames" / cam
            if "extract" in stages:
                vp = Path(args.dataset_dir) / "videos" / f"observation.images.{cam}" / "chunk-000" / "file-000.mp4"
                if not vp.exists():
                    raise FileNotFoundError(f"Missing video file: {vp}")
                print(f"  [extract] {cam} -> frames {start_frame}..{start_frame + n_frames - 1}")
                cam_frame_paths[cam] = extract_episode_camera(vp, fdir, start_frame, n_frames, overwrite=args.overwrite)
            else:
                cam_frame_paths[cam] = sorted(fdir.glob("*.jpg"))[:n_frames]
                if len(cam_frame_paths[cam]) < n_frames:
                    raise FileNotFoundError(f"Run --stage extract first for {fdir} (found {len(cam_frame_paths[cam])}/{n_frames})")

        # 2. SEGMENT
        if "segment" in stages:
            overlay_tiles_f0: list[np.ndarray] = []
            overlay_tiles_mid: list[np.ndarray] = []
            mid_idx = n_frames // 2
            sam3_bundle = None
            for cam in active_cams:
                mdir = ep_dir / "masks" / cam
                mdir.mkdir(parents=True, exist_ok=True)
                out_npz = mdir / "masks.npz"
                if out_npz.exists() and not args.overwrite and not args.merge_masks:
                    data = np.load(out_npz)
                    masks_c = {k: data[k].astype(bool) for k in ("robot", "screwdriver", "cup", "bg_table")}
                    print(f"  [segment] Reusing cached masks: {out_npz}")
                elif args.seg_backend == "sam3":
                    import torch

                    base_m = None
                    if args.merge_masks and out_npz.exists():
                        d_old = np.load(out_npz)
                        base_m = {k: d_old[k].astype(bool) for k in ("robot", "screwdriver", "cup")}
                        print(f"  [segment] Merging {list(target_groups)} into cached {out_npz}...")

                    dev = "cuda" if torch.cuda.is_available() else "cpu"
                    if sam3_bundle is None:
                        sam3_id = args.sam3_model or cfg["sam3"]["model_id"]
                        sam3_bundle = load_sam3_video_model(sam3_id, device=dev)
                    s_model, s_proc, s_dtype = sam3_bundle
                    print(f"  [segment] SAM 3 tracking {cam} ({n_frames} frames on {dev}, targets={list(target_groups)})...")
                    masks_c = run_sam3_video_segment(
                        s_model, s_proc, s_dtype, cam_frame_paths[cam], cam, cfg, device=dev,
                        target_groups=target_groups, base_masks=base_m,
                    )
                    np.savez_compressed(out_npz, **{k: v.astype(np.uint8) for k, v in masks_c.items()})
                elif args.seg_backend == "sam2":
                    import torch

                    ckpt = Path(args.sam2_ckpt)
                    if not ckpt.exists():
                        raise FileNotFoundError(f"SAM 2.1 checkpoint missing: {ckpt} (run deploy/setup_part1_vace_colab.sh)")
                    dev = "cuda" if torch.cuda.is_available() else "cpu"
                    print(f"  [segment] SAM 2.1 tracking {cam} ({n_frames} frames on {dev})...")
                    masks_c = run_sam2_video_segment(ep_dir / "frames" / cam, cam, cfg, ckpt, n_frames, device=dev)
                    np.savez_compressed(out_npz, **{k: v.astype(np.uint8) for k, v in masks_c.items()})
                else:
                    print(f"  [segment] Heuristic masking {cam} ({n_frames} frames)...")
                    masks_c = run_heuristic_video_segment(cam_frame_paths[cam], cam)
                    np.savez_compressed(out_npz, **{k: v.astype(np.uint8) for k, v in masks_c.items()})

                f0 = cv2.imread(str(cam_frame_paths[cam][0]))
                m0 = {k: v[0] for k, v in masks_c.items()}
                prev_cam = ep_dir / "masks" / f"preview_{cam}_f0.jpg"
                save_mask_overlay(f0, m0, prev_cam, title=f"{cam} f0 ({args.seg_backend})")
                overlay_tiles_f0.append(cv2.resize(cv2.imread(str(prev_cam)), (tile_w, tile_h)))

                fmid = cv2.imread(str(cam_frame_paths[cam][mid_idx]))
                mmid = {k: v[mid_idx] for k, v in masks_c.items()}
                prev_mid = ep_dir / "masks" / f"preview_{cam}_f{mid_idx}.jpg"
                save_mask_overlay(fmid, mmid, prev_mid, title=f"{cam} f{mid_idx} ({args.seg_backend})")
                overlay_tiles_mid.append(cv2.resize(cv2.imread(str(prev_mid)), (tile_w, tile_h)))

            if sam3_bundle is not None:
                import torch

                del sam3_bundle
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if len(active_cams) == 4:
                mosaic_ov0 = np.vstack([np.hstack([overlay_tiles_f0[0], overlay_tiles_f0[1]]), np.hstack([overlay_tiles_f0[2], overlay_tiles_f0[3]])])
                cv2.imwrite(str(ep_dir / "masks" / "preview_4cam_masks_f0.jpg"), mosaic_ov0)
                mosaic_ovm = np.vstack([np.hstack([overlay_tiles_mid[0], overlay_tiles_mid[1]]), np.hstack([overlay_tiles_mid[2], overlay_tiles_mid[3]])])
                cv2.imwrite(str(ep_dir / "masks" / f"preview_4cam_masks_f{mid_idx}.jpg"), mosaic_ovm)
                print(f"  [segment] Saved 4-cam mask previews -> preview_4cam_masks_f0.jpg & preview_4cam_masks_f{mid_idx}.jpg")
            else:
                print(f"  [segment] Saved mask previews for {active_cams} in {ep_dir / 'masks'}")

        # 3. AUGMENT
        aug_dir = ep_dir / "augmented" / profile["name"]
        if "augment" in stages:
            aug_dir.mkdir(parents=True, exist_ok=True)
            for cam in active_cams:
                orig_frames = [cv2.imread(str(p)) for p in cam_frame_paths[cam]]
                mask_npz = np.load(ep_dir / "masks" / cam / "masks.npz")
                masks_c = {k: mask_npz[k].astype(bool) for k in ("robot", "screwdriver", "cup", "bg_table")}
                h, w = orig_frames[0].shape[:2]

                if args.bg_mode == "keep_orig":
                    aug_frames = []
                    for i in tqdm(range(n_frames), desc=f"  [recolor {cam}]", leave=False):
                        f_out = orig_frames[i].copy()
                        if args.object_recolor == "lab":
                            f_out = recolor_lab_masked(f_out, masks_c["screwdriver"][i], profile.get("screwdriver_lab", {}))
                            f_out = recolor_lab_masked(f_out, masks_c["cup"][i], profile.get("cup_lab", {}))
                        aug_frames.append(f_out)
                elif args.bg_mode == "vace" and vace_pipe is not None:
                    if args.bg_mask_mode == "tabletop_protect":
                        bg_masks = build_tabletop_only_bg_mask(orig_frames, masks_c, cam_name=cam)
                    else:
                        bg_masks = masks_c["bg_table"]
                    mid_idx = n_frames // 2
                    save_tabletop_mask_preview(
                        orig_frames[0], bg_masks[0], ep_dir / "masks" / f"preview_tabletop_{cam}_f0.jpg",
                        title=f"{cam} f0 editable tabletop (green)",
                    )
                    save_tabletop_mask_preview(
                        orig_frames[mid_idx], bg_masks[mid_idx], ep_dir / "masks" / f"preview_tabletop_{cam}_f{mid_idx}.jpg",
                        title=f"{cam} f{mid_idx} editable tabletop (green)",
                    )
                    np.savez_compressed(ep_dir / "masks" / cam / "tabletop_bg.npz", bg_table=bg_masks.astype(np.uint8))
                    print(f"  [augment] WanVACE ({args.vace_model}) on {cam} (stride={args.vace_stride}, steps={args.vace_steps}, recolor={args.object_recolor})...")
                    bg_frames = run_vace_masked_bg(
                        pipe=vace_pipe,
                        frames_bgr=orig_frames,
                        bg_masks=bg_masks,
                        prompt=profile["vace_prompt"],
                        negative_prompt=profile["vace_negative"],
                        chunk_frames=args.vace_chunk_frames,
                        num_steps=args.vace_steps,
                        guidance_scale=args.vace_guidance,
                        stride=args.vace_stride,
                        seed=42 + ep_id,
                    )
                    aug_frames = [
                        hard_composite_fg(
                            bg_frames[i], orig_frames[i], ~bg_masks[i], masks_c["screwdriver"][i], masks_c["cup"][i],
                            profile, object_recolor=(args.object_recolor == "lab"),
                        )
                        for i in tqdm(range(n_frames), desc=f"  [composite {cam}]", leave=False)
                    ]
                else:
                    if args.bg_mask_mode == "tabletop_protect":
                        bg_masks = build_tabletop_only_bg_mask(orig_frames, masks_c, cam_name=cam)
                    else:
                        bg_masks = masks_c["bg_table"]
                    tex = make_procedural_tabletop(profile["bg_style"], h, w, seed=100 + ep_id)
                    bg_frames = [blend_pbr_tabletop(orig_frames[i], bg_masks[i], tex) for i in range(n_frames)]
                    aug_frames = [
                        hard_composite_fg(
                            bg_frames[i], orig_frames[i], ~bg_masks[i], masks_c["screwdriver"][i], masks_c["cup"][i],
                            profile, object_recolor=(args.object_recolor == "lab"),
                        )
                        for i in tqdm(range(n_frames), desc=f"  [composite {cam}]", leave=False)
                    ]
                write_video_mp4(aug_frames, aug_dir / f"aug_{cam}.mp4", fps=fps)

        # 4. VERIFY & PACK
        if "verify" in stages:
            cam_orig: dict[str, list[np.ndarray]] = {}
            cam_aug: dict[str, list[np.ndarray]] = {}
            cam_qa: dict[str, Any] = {}
            thr = cfg["qa_thresholds"]
            all_pass = True

            for cam in active_cams:
                orig_frames = [cv2.imread(str(p)) for p in cam_frame_paths[cam]]
                aug_mp4 = aug_dir / f"aug_{cam}.mp4"
                aug_frames = read_episode_frames_cv2(aug_mp4, 0, n_frames)
                mask_npz = np.load(ep_dir / "masks" / cam / "masks.npz")
                masks_c = {k: mask_npz[k].astype(bool) for k in ("robot", "screwdriver", "cup", "bg_table")}

                metrics = evaluate_action_invariance(orig_frames, aug_frames, masks_c, sample_step=5)
                passed = (
                    metrics["fg_edge_iou"] >= thr["min_robot_obj_iou"]
                    and metrics["median_edge_shift_px"] <= thr["max_edge_shift_px"]
                    and metrics["flicker_ratio"] <= thr["max_flicker_ratio"]
                )
                metrics["pass"] = bool(passed)
                all_pass = all_pass and passed
                cam_qa[cam] = metrics
                cam_orig[cam] = orig_frames
                cam_aug[cam] = aug_frames
                print(
                    f"  [QA] {cam:16s} | edge_IoU={metrics['fg_edge_iou']:.4f} | "
                    f"shift={metrics['median_edge_shift_px']:.2f}px | "
                    f"dE={metrics['screwdriver_delta_e']:.1f} | "
                    f"flicker={metrics['flicker_ratio']:.2f}x | {'PASS' if passed else 'CHECK'}"
                )

            pname = profile["name"]
            mosaic_path = None
            if len(active_cams) == 4:
                aug_mosaics: list[np.ndarray] = []
                cmp_frames: list[np.ndarray] = []
                for i in range(n_frames):
                    ot = [cv2.resize(cam_orig[c][i], (tile_w, tile_h)) for c in all_cams]
                    at = [cv2.resize(cam_aug[c][i], (tile_w, tile_h)) for c in all_cams]
                    om = np.vstack([np.hstack([ot[0], ot[1]]), np.hstack([ot[2], ot[3]])])
                    am = np.vstack([np.hstack([at[0], at[1]]), np.hstack([at[2], at[3]])])
                    aug_mosaics.append(am)
                    cmp_frames.append(np.hstack([om, am]))

                mosaic_path = aug_dir / f"aug_ep_{ep_id:03d}_{pname}_4cam_{n_frames}f_{int(fps)}fps.mp4"
                cmp_path = aug_dir / f"compare_ep_{ep_id:03d}_{pname}.mp4"
                write_video_mp4(aug_mosaics, mosaic_path, fps=fps)
                write_video_mp4(cmp_frames, cmp_path, fps=fps)
                prev_f0_path = aug_dir / f"preview_ep_{ep_id:03d}_{pname}_f0.jpg"
                cv2.imwrite(str(prev_f0_path), cmp_frames[0])
                print(f"  [verify] Saved mosaic -> {mosaic_path}")
            else:
                cam0 = active_cams[0]
                cmp_frames = [np.hstack([cam_orig[cam0][i], cam_aug[cam0][i]]) for i in range(n_frames)]
                cmp_path = aug_dir / f"compare_ep_{ep_id:03d}_{pname}_{cam0}.mp4"
                write_video_mp4(cmp_frames, cmp_path, fps=fps)
                prev_f0_path = aug_dir / f"preview_ep_{ep_id:03d}_{pname}_{cam0}_f0.jpg"
                cv2.imwrite(str(prev_f0_path), cmp_frames[0])

            ep_report = {
                "episode_id": ep_id,
                "profile": pname,
                "bg_mode": args.bg_mode,
                "views": active_cams,
                "seg_backend": args.seg_backend,
                "frames": n_frames,
                "fps": fps,
                "all_cams_pass": all_pass,
                "cameras": cam_qa,
                "mosaic_mp4": str(mosaic_path.relative_to(out_root)) if mosaic_path else None,
                "compare_mp4": str(cmp_path.relative_to(out_root)),
                "elapsed_sec": round(time.perf_counter() - t_ep, 2),
            }
            with open(aug_dir / "qa_report.json", "w", encoding="utf-8") as f:
                json.dump(ep_report, f, indent=2)
            qa_summary.append(ep_report)
            print(f"  [verify] Saved compare video -> {cmp_path}")
            print(f"  [verify] Saved preview -> {prev_f0_path}")

    if qa_summary:
        sum_path = out_root / "part1_qa_summary.json"
        with open(sum_path, "w", encoding="utf-8") as f:
            json.dump(qa_summary, f, indent=2)
        print(f"\nSaved QA summary -> {sum_path}")


if __name__ == "__main__":
    main()
