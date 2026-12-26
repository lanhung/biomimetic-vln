"""Biomimetic Foveated Vision Encoder (Peripheral Downsampling + Edge ROI Extraction).

Implements:
1. Low-resolution global peripheral stream (default 112x112) preserving coarse room layout.
2. Edge-side Top-K (<=2) high-resolution foveal ROI extraction (default 224x224) combining:
   - Depth-discontinuity doorway / passage detector (geometric affordance)
   - High-chroma / semantic saliency detector (target beacons, furniture, signs)
   - Optional pluggable neural edge detector hook (e.g., YOLO-Nano / MobileNet-SSD)
3. Exact pixel-budget and ViT vision-token accounting (compatible with Qwen2.5-VL / Qwen3-VL 28px merged patch grid).
"""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image

from biomimetic_vln.core.schemas import FoveatedObservation, ROICrop


@dataclass
class VisionCompressionStats:
    """Quantitative pixel and ViT token compression accounting."""

    raw_pixels: int
    foveated_pixels: int
    pixel_reduction_ratio: float
    raw_vision_tokens_est: int
    foveated_vision_tokens_est: int
    token_reduction_ratio: float
    num_rois: int


def encode_image_b64(img_rgb: np.ndarray, size: Optional[Tuple[int, int]] = None, quality: int = 80) -> str:
    """Resize (optional) and JPEG-encode an RGB uint8 numpy image to base64 string."""
    pil_img = Image.fromarray(img_rgb.astype(np.uint8)).convert("RGB")
    if size is not None and pil_img.size != size:
        pil_img = pil_img.resize(size, Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def estimate_vit_tokens(width: int, height: int, patch_size: int = 14, merge_factor: int = 2) -> int:
    """Estimate vision tokens for modern dynamic-resolution VLMs (Qwen2.5-VL / Qwen3-VL).

    Qwen2.5-VL uses patch_size=14 with 2x2 spatial token merging (effective stride 28px).
    """
    stride = patch_size * merge_factor
    grid_w = max(1, math.ceil(width / stride))
    grid_h = max(1, math.ceil(height / stride))
    return grid_w * grid_h


def build_foveated_mosaic(
    obs: FoveatedObservation,
    canvas_size: Tuple[int, int] = (336, 224),
    quality: int = 82,
) -> Tuple[str, int, int]:
    """Composite peripheral panorama + Top-2 foveal saccade crops into ONE unified retinal canvas.

    Eliminates per-image cloud API tile overhead (1 image instead of 3) while drawing matching
    color-coded saccade boxes on the peripheral view so S2 preserves exact spatial correspondence.
    Default 336x224 = 75,264 px (96 dynamic-ViT tokens: -76.8% vs VGA, -92.0% vs 720p).
    """
    from PIL import ImageDraw

    cw, ch = canvas_size
    left_w = cw // 2
    right_w = cw - left_w
    canvas = Image.new("RGB", (cw, ch), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)

    # Decode and place peripheral global view on the left half
    periph = Image.open(io.BytesIO(base64.b64decode(obs.peripheral_b64))).convert("RGB")
    periph_resized = periph.resize((left_w, ch), Image.Resampling.BILINEAR)
    canvas.paste(periph_resized, (0, 0))

    colors = [(0, 220, 255), (255, 190, 0)]  # ROI-1 cyan, ROI-2 amber
    crops = obs.fovea_crops[:2]
    n_crops = len(crops)

    for idx, crop in enumerate(crops):
        col = colors[idx % len(colors)]
        # Draw saccade box on peripheral view (left half)
        x1 = int(round(crop.bbox_norm[0] * left_w))
        y1 = int(round(crop.bbox_norm[1] * ch))
        x2 = int(round(crop.bbox_norm[2] * left_w))
        y2 = int(round(crop.bbox_norm[3] * ch))
        draw.rectangle([x1, y1, max(x1 + 2, x2), max(y1 + 2, y2)], outline=col, width=2)

        # Decode and paste high-res foveal saccade crop on the right half
        slot_h = ch // max(1, n_crops)
        y_off = idx * slot_h
        h_box = slot_h if idx < n_crops - 1 else (ch - y_off)
        crop_img = Image.open(io.BytesIO(base64.b64decode(crop.image_b64))).convert("RGB")
        crop_resized = crop_img.resize((right_w, h_box), Image.Resampling.BILINEAR)
        canvas.paste(crop_resized, (left_w, y_off))
        draw.rectangle([left_w, y_off, cw - 1, y_off + h_box - 1], outline=col, width=2)

    # Thin divider between peripheral field and foveal saccades
    draw.line([(left_w, 0), (left_w, ch)], fill=(230, 230, 230), width=1)

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii"), cw, ch


class FoveatedVisionProcessor:
    """Compresses raw high-res RGB-D into a FoveatedObservation packet for S2."""

    def __init__(
        self,
        peripheral_size: Tuple[int, int] = (112, 112),
        fovea_crop_size: Tuple[int, int] = (224, 224),
        max_fovea_rois: int = 2,
        jpeg_quality: int = 80,
        doorway_depth_jump_m: float = 1.2,
        patch_size_px: int = 14,
        vit_merge_factor: int = 2,
        external_detector: Optional[Callable[[np.ndarray, np.ndarray], List[Tuple[str, List[float], float]]]] = None,
    ) -> None:
        self.peripheral_size = peripheral_size
        self.fovea_crop_size = fovea_crop_size
        self.max_fovea_rois = min(max_fovea_rois, 2)
        self.jpeg_quality = jpeg_quality
        self.doorway_depth_jump_m = doorway_depth_jump_m
        self.patch_size_px = patch_size_px
        self.vit_merge_factor = vit_merge_factor
        self.external_detector = external_detector

    def process(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        pose: Dict[str, float],
        timestamp: float,
        local_obstacle_map: Optional[Dict[str, float]] = None,
    ) -> FoveatedObservation:
        """Convert raw RGB-D into a strictly-typed FoveatedObservation."""
        h, w = rgb.shape[:2]

        # 1. Peripheral low-resolution stream (global spatial layout)
        peripheral_b64 = encode_image_b64(rgb, size=self.peripheral_size, quality=self.jpeg_quality)

        # 2. Extract candidate ROIs (external neural detector or fast edge geometric + saliency extractor)
        candidates = self._extract_roi_candidates(rgb, depth)

        # Non-maximum suppression & Top-K cap (<=2)
        selected = self._nms_select(candidates, max_k=self.max_fovea_rois, iou_thresh=0.35)

        fovea_crops: List[ROICrop] = []
        for label, bbox, conf in selected:
            x1_px = max(0, min(w - 2, int(round(bbox[0] * w))))
            y1_px = max(0, min(h - 2, int(round(bbox[1] * h))))
            x2_px = max(x1_px + 2, min(w, int(round(bbox[2] * w))))
            y2_px = max(y1_px + 2, min(h, int(round(bbox[3] * h))))

            crop_rgb = rgb[y1_px:y2_px, x1_px:x2_px]
            crop_depth = depth[y1_px:y2_px, x1_px:x2_px]
            valid_d = crop_depth[(crop_depth > 0.08) & np.isfinite(crop_depth)]
            depth_m = float(np.median(valid_d)) if valid_d.size > 0 else 5.0

            crop_b64 = encode_image_b64(crop_rgb, size=self.fovea_crop_size, quality=self.jpeg_quality)
            fovea_crops.append(
                ROICrop(
                    label=label,
                    bbox_norm=[round(float(c), 4) for c in bbox],
                    image_b64=crop_b64,
                    depth_m=round(depth_m, 3),
                    confidence=round(float(np.clip(conf, 0.0, 1.0)), 3),
                )
            )

        if local_obstacle_map is None:
            local_obstacle_map = self._compute_obstacle_map(depth)

        return FoveatedObservation(
            timestamp=float(timestamp),
            pose={k: round(float(v), 4) for k, v in pose.items()},
            peripheral_b64=peripheral_b64,
            fovea_crops=fovea_crops,
            local_obstacle_map={k: round(float(v), 3) for k, v in local_obstacle_map.items()},
            raw_resolution=[w, h],
            peripheral_resolution=[self.peripheral_size[0], self.peripheral_size[1]],
            fovea_resolution=[self.fovea_crop_size[0], self.fovea_crop_size[1]],
        )

    def compute_compression_stats(
        self, raw_shape: Tuple[int, int], obs: FoveatedObservation, num_views: int = 1
    ) -> VisionCompressionStats:
        """Compute exact pixel and ViT vision token savings vs full-resolution raw transmission."""
        raw_h, raw_w = raw_shape[:2]
        raw_pixels = raw_h * raw_w * num_views
        periph_w, periph_h = self.peripheral_size
        fov_w, fov_h = self.fovea_crop_size

        foveated_pixels = periph_w * periph_h + len(obs.fovea_crops) * (fov_w * fov_h)
        pixel_reduction = 1.0 - (foveated_pixels / float(max(raw_pixels, 1)))

        raw_tokens = estimate_vit_tokens(raw_w, raw_h, self.patch_size_px, self.vit_merge_factor) * num_views
        fov_tokens = estimate_vit_tokens(periph_w, periph_h, self.patch_size_px, self.vit_merge_factor) + len(
            obs.fovea_crops
        ) * estimate_vit_tokens(fov_w, fov_h, self.patch_size_px, self.vit_merge_factor)
        token_reduction = 1.0 - (fov_tokens / float(max(raw_tokens, 1)))

        return VisionCompressionStats(
            raw_pixels=raw_pixels,
            foveated_pixels=foveated_pixels,
            pixel_reduction_ratio=pixel_reduction,
            raw_vision_tokens_est=raw_tokens,
            foveated_vision_tokens_est=fov_tokens,
            token_reduction_ratio=token_reduction,
            num_rois=len(obs.fovea_crops),
        )

    def _extract_roi_candidates(
        self, rgb: np.ndarray, depth: np.ndarray
    ) -> List[Tuple[str, List[float], float]]:
        """Extract candidate ROIs: pluggable external detector + depth-doorway + visual saliency."""
        candidates: List[Tuple[str, List[float], float]] = []
        if self.external_detector is not None:
            candidates.extend(self.external_detector(rgb, depth))

        # 1. Depth-discontinuity doorway / open passage detector (fast O(W) edge scan)
        candidates.extend(self._detect_depth_doorways(depth))

        # 2. High-chroma & edge-contrast landmark / object saliency detector
        candidates.extend(self._detect_salient_landmarks(rgb, depth))

        return candidates

    def _detect_depth_doorways(self, depth: np.ndarray) -> List[Tuple[str, List[float], float]]:
        h, w = depth.shape[:2]
        band = depth[int(h * 0.25) : int(h * 0.72), :]
        valid_band = np.where((band > 0.1) & np.isfinite(band), band, np.nan)
        with np.errstate(all="ignore"):
            col_depth = np.nanmedian(valid_band, axis=0)
        col_depth = np.nan_to_num(col_depth, nan=3.0)

        # Smooth 1D profile and find sharp depth jumps (openings/doorways)
        k = max(3, w // 64)
        kernel = np.ones(k, dtype=np.float32) / float(k)
        smooth = np.convolve(col_depth, kernel, mode="same")
        grad = np.diff(smooth)

        rois: List[Tuple[str, List[float], float]] = []
        # Find local deep valleys (farther than immediate neighbors by doorway_depth_jump_m)
        step = max(4, w // 32)
        baseline_d = float(np.percentile(smooth, 40))
        deep_mask = smooth > (baseline_d + self.doorway_depth_jump_m)

        if np.any(deep_mask):
            idx = np.where(deep_mask)[0]
            splits = np.where(np.diff(idx) > step)[0] + 1
            segments = np.split(idx, splits)
            for seg in segments:
                if len(seg) < max(6, int(w * 0.04)):
                    continue
                x1 = max(0.0, (seg[0] - w * 0.03) / float(w))
                x2 = min(1.0, (seg[-1] + w * 0.03) / float(w))
                if (x2 - x1) > 0.55:
                    # Shrink around the deepest peak to keep foveal crop tight
                    peak = int(seg[np.argmax(smooth[seg])])
                    x1 = max(0.0, peak / float(w) - 0.16)
                    x2 = min(1.0, peak / float(w) + 0.16)
                jump = float(np.max(smooth[seg]) - baseline_d)
                conf = min(0.96, 0.55 + 0.15 * jump)
                rois.append(("doorway_or_passage", [x1, 0.18, x2, 0.82], conf))

        # Fallback: strong single-side depth discontinuity (corner/corridor turn)
        if not rois and grad.size > 0:
            max_jump_idx = int(np.argmax(np.abs(grad)))
            max_jump = float(np.abs(grad[max_jump_idx]))
            if max_jump > 0.35:
                cx = max_jump_idx / float(w)
                x1 = max(0.0, cx - 0.15)
                x2 = min(1.0, cx + 0.15)
                rois.append(("depth_corner", [x1, 0.20, x2, 0.80], min(0.85, 0.45 + max_jump * 0.3)))

        return rois

    def _detect_salient_landmarks(
        self, rgb: np.ndarray, depth: np.ndarray
    ) -> List[Tuple[str, List[float], float]]:
        """Fast grid-based visual saliency (chroma + local texture contrast) for landmark/object crops."""
        h, w = rgb.shape[:2]
        # Downsample to 48x64 for <1ms saliency evaluation
        small = np.asarray(Image.fromarray(rgb).resize((64, 48), Image.Resampling.BILINEAR), dtype=np.float32)
        cmax = np.max(small, axis=2)
        cmin = np.min(small, axis=2)
        saturation = (cmax - cmin) / np.maximum(cmax, 1.0)

        # Edge magnitude (Sobel-like finite difference)
        gray = 0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]
        gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
        gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
        edge_energy = np.clip((gx + gy) / 180.0, 0.0, 1.0)

        # Combine chroma + edge contrast, focusing on middle vertical region
        sal = 0.65 * saturation + 0.35 * edge_energy
        sal[:6, :] *= 0.2   # suppress ceiling
        sal[42:, :] *= 0.2  # suppress immediate floor

        rois: List[Tuple[str, List[float], float]] = []
        # Find top salient peak on an 8x6 coarse grid
        gh, gw = 6, 8
        bh, bw = 48 // gh, 64 // gw
        scores: List[Tuple[float, int, int]] = []
        for r in range(1, gh - 1):
            for c in range(gw):
                cell = sal[r * bh : (r + 1) * bh, c * bw : (c + 1) * bw]
                scores.append((float(np.mean(cell)), r, c))
        scores.sort(reverse=True)

        if scores and scores[0][0] > 0.16:
            best_score, r, c = scores[0]
            cx = (c + 0.5) / float(gw)
            cy = (r + 0.5) / float(gh)
            x1 = max(0.0, cx - 0.16)
            x2 = min(1.0, cx + 0.16)
            y1 = max(0.05, cy - 0.22)
            y2 = min(0.95, cy + 0.22)
            # Check if high saturation -> likely colored sign/object landmark
            label = "salient_landmark" if float(np.max(saturation[r * bh : (r + 1) * bh, c * bw : (c + 1) * bw])) > 0.45 else "scene_feature"
            rois.append((label, [x1, y1, x2, y2], min(0.92, 0.40 + best_score)))

        return rois

    @staticmethod
    def _compute_obstacle_map(depth: np.ndarray) -> Dict[str, float]:
        h, w = depth.shape[:2]
        band = depth[int(h * 0.25) : int(h * 0.72), :]
        c1, c2 = int(w * 0.33), int(w * 0.67)
        out: Dict[str, float] = {}
        for name, patch in (("left_m", band[:, :c1]), ("front_m", band[:, c1:c2]), ("right_m", band[:, c2:])):
            valid = patch[(patch > 0.08) & np.isfinite(patch)]
            out[name] = float(np.clip(np.percentile(valid, 10), 0.05, 10.0)) if valid.size else 10.0
        return out

    @staticmethod
    def _iou(a: List[float], b: List[float]) -> float:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        denom = area_a + area_b - inter
        return inter / denom if denom > 1e-6 else 0.0

    def _nms_select(
        self, candidates: List[Tuple[str, List[float], float]], max_k: int, iou_thresh: float
    ) -> List[Tuple[str, List[float], float]]:
        ranked = sorted(candidates, key=lambda x: x[2], reverse=True)
        selected: List[Tuple[str, List[float], float]] = []
        for cand in ranked:
            if len(selected) >= max_k:
                break
            if all(self._iou(cand[1], prev[1]) < iou_thresh for prev in selected):
                selected.append(cand)
        return selected
