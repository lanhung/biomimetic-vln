"""Phase 2 Verification: Foveated Vision Compression (>= 70% pixel & ViT token reduction)."""

from __future__ import annotations

import base64
import io
import numpy as np
from PIL import Image

from biomimetic_vln.adapters.mock_sim_robot import MockSimRobot
from biomimetic_vln.core.foveated_vision import (
    FoveatedVisionProcessor,
    build_foveated_mosaic,
    estimate_vit_tokens,
)


def test_foveated_vision_720p_and_1080p_compression() -> None:
    processor = FoveatedVisionProcessor(
        peripheral_size=(112, 112),
        fovea_crop_size=(224, 224),
        max_fovea_rois=2,
    )

    for (w, h) in [(1280, 720), (1920, 1080)]:
        sim = MockSimRobot(width=w, height=h)
        sim.reset(x=5.0, y=0.0, yaw=-0.15)
        rgb, depth = sim.get_rgbd()

        obs = processor.process(
            rgb=rgb,
            depth=depth,
            pose=sim.get_pose(),
            timestamp=1.0,
            local_obstacle_map=sim.get_obstacle_sectors(depth),
        )
        stats = processor.compute_compression_stats(rgb.shape[:2], obs, num_views=1)

        # Verify Pydantic bounds and decoded image sizes
        assert len(obs.fovea_crops) <= 2
        periph_img = Image.open(io.BytesIO(base64.b64decode(obs.peripheral_b64)))
        assert periph_img.size == (112, 112)
        for crop in obs.fovea_crops:
            crop_img = Image.open(io.BytesIO(base64.b64decode(crop.image_b64)))
            assert crop_img.size == (224, 224)
            assert crop.depth_m > 0.0

        # Acceptance criterion: >= 70% reduction in pixels AND estimated vision tokens
        assert stats.pixel_reduction_ratio >= 0.70, (
            f"Expected >=70% pixel reduction for {w}x{h}, got {stats.pixel_reduction_ratio:.2%}"
        )
        assert stats.token_reduction_ratio >= 0.70, (
            f"Expected >=70% vision token reduction for {w}x{h}, got {stats.token_reduction_ratio:.2%}"
        )


def test_foveated_vision_multiview_compression() -> None:
    """Multi-view (e.g., 3-camera 720p rig) must achieve > 90% compression."""
    processor = FoveatedVisionProcessor()
    sim = MockSimRobot(width=1280, height=720)
    rgb, depth = sim.get_rgbd()
    obs = processor.process(rgb=rgb, depth=depth, pose=sim.get_pose(), timestamp=2.0)
    stats = processor.compute_compression_stats(rgb.shape[:2], obs, num_views=3)

    assert stats.pixel_reduction_ratio >= 0.90
    assert stats.token_reduction_ratio >= 0.90


def test_doorway_and_target_roi_detection() -> None:
    """Foveated processor should detect doorway depth discontinuity and high-chroma target."""
    processor = FoveatedVisionProcessor()
    sim = MockSimRobot(width=640, height=360)
    # Position near doorway facing right into the side room with red target box
    sim.reset(x=7.5, y=-0.4, yaw=-1.57)
    rgb, depth = sim.get_rgbd()
    obs = processor.process(rgb=rgb, depth=depth, pose=sim.get_pose(), timestamp=3.0)

    assert len(obs.fovea_crops) >= 1
    assert len(obs.fovea_crops) <= 2
    assert set(obs.local_obstacle_map.keys()) == {"front_m", "left_m", "right_m"}


def test_unified_foveated_retinal_mosaic() -> None:
    """Unified single-canvas Foveated Retinal Mosaic must emit one 336x224 image (96 ViT tokens)."""
    processor = FoveatedVisionProcessor()
    sim = MockSimRobot(width=640, height=480)
    sim.reset(x=7.5, y=-0.4, yaw=-1.57)
    rgb, depth = sim.get_rgbd()
    obs = processor.process(rgb=rgb, depth=depth, pose=sim.get_pose(), timestamp=4.0)

    mosaic_b64, w, h = build_foveated_mosaic(obs, canvas_size=(336, 224))
    assert (w, h) == (336, 224)
    mosaic_img = Image.open(io.BytesIO(base64.b64decode(mosaic_b64)))
    assert mosaic_img.size == (336, 224)

    mosaic_tokens = estimate_vit_tokens(336, 224)
    vga_tokens = estimate_vit_tokens(640, 480)
    hd_tokens = estimate_vit_tokens(1280, 720)
    assert mosaic_tokens == 96
    assert 1.0 - mosaic_tokens / vga_tokens >= 0.76
    assert 1.0 - mosaic_tokens / hd_tokens >= 0.91

